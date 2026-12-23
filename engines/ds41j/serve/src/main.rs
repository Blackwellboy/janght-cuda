//! `janght-serve` — Clean-room async Rust HTTP/SSE & lockstep worker server for `janght-cuda`.

use janght_serve::api::{handle_http_request, ServerState};
use janght_serve::cli::{env_u32_first, parse_cli_from_env, resolve_api_key};
use janght_serve::driver::EngineDriver;
use janght_serve::ffi::{
    check_live_scaffold_guard, DynamicEngine, EngineOpenParams, JanghtTokenEventC,
    JANGHT_ERR_MISSING,
};
use janght_serve::http::{
    max_http_connections, read_http_request, write_all_deadline, write_simple_error,
    HttpConnGuard, HttpReadError, MAX_REQ_BYTES, READ_TIMEOUT,
};
use janght_serve::tokenizer::{configured_tok_threads, ModelTokenizer};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::net::TcpListener;

static SHUTDOWN_FLAG: AtomicBool = AtomicBool::new(false);

extern "C" fn handle_shutdown_signal(sig: libc::c_int) {
    SHUTDOWN_FLAG.store(true, Ordering::SeqCst);
    unsafe {
        libc::signal(sig, libc::SIG_DFL);
    }
}

fn install_signal_handlers() {
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_IGN);
        libc::signal(
            libc::SIGINT,
            handle_shutdown_signal as *const () as libc::sighandler_t,
        );
        libc::signal(
            libc::SIGTERM,
            handle_shutdown_signal as *const () as libc::sighandler_t,
        );
    }
}

fn run_worker_loop(engine: DynamicEngine, rank: u32, world_size: u32) -> i32 {
    let caps = *engine.caps();
    eprintln!(
        "janght-serve worker rank={rank} world_size={world_size} (no HTTP listener; abi={}, features=0x{:x}, max_ctx={}, glp={}, vision={}, ns=0x{:016x})",
        caps.abi_version,
        caps.features,
        caps.max_ctx_len,
        caps.glp_enabled,
        caps.vision_active,
        caps.cache_namespace_id,
    );

    let mut buf = [JanghtTokenEventC::default(); 64];
    let mut sig_deadline: Option<Instant> = None;

    loop {
        if SHUTDOWN_FLAG.load(Ordering::Acquire) {
            let dl = sig_deadline.get_or_insert_with(|| Instant::now() + Duration::from_secs(6));
            if Instant::now() >= *dl {
                eprintln!(
                    "janght-serve worker rank={rank} shutdown grace elapsed; closing engine cleanly"
                );
                return 0;
            }
        }
        match engine.step(&mut buf) {
            Ok(_) => {}
            Err(JANGHT_ERR_MISSING) => {
                eprintln!(
                    "janght-serve worker rank={rank} received shutdown command; closing engine cleanly"
                );
                return 0;
            }
            Err(rc) => {
                if SHUTDOWN_FLAG.load(Ordering::Acquire) {
                    eprintln!(
                        "janght-serve worker rank={rank} exiting cleanly during shutdown (rc={rc})"
                    );
                    return 0;
                }
                eprintln!("janght-serve worker rank={rank} fatal engine step error rc={rc}");
                return 1;
            }
        }
    }
}

fn main() {
    let cli = match parse_cli_from_env() {
        Ok(c) => c,
        Err(err) => {
            eprintln!("janght-serve: {err}");
            std::process::exit(2);
        }
    };

    let max_ctx_len = env_u32_first(&["JANGHT_MAX_MODEL_LEN", "DS41_MAX_MODEL_LEN"], 1_048_576);
    let kv_pool_tokens = env_u32_first(
        &["DS41_KV_TOKENS", "DS41J_KV_POOL_TOKENS", "JANGHT_KV_TOKENS"],
        2_097_152,
    );
    let min_free_ram_mib = env_u32_first(&["JANGHT_MIN_FREE_MIB", "DS41_MIN_FREE_MIB"], 8192);

    let open_params = EngineOpenParams {
        lib_path: cli.lib_path.clone(),
        rank: cli.rank,
        world_size: cli.world_size,
        max_ctx_len,
        kv_pool_tokens,
        max_slots: cli.max_slots,
        min_free_ram_mib,
        enable_prefix_reuse: true,
        enable_sam_draft: true,
        enable_adaptive_depth: true,
        enable_prefill_repl: false,
        enable_vision: cli.enable_vision,
        pack_path: cli.pack_path.clone(),
        peers: cli.peers.clone(),
        verbs: cli.verbs.clone(),
        glp_path: cli.glp_path.clone(),
        glp_alpha: cli.glp_alpha,
        vision_pack_path: cli.vision_pack_path.clone(),
    };

    let engine = match DynamicEngine::open(&open_params) {
        Ok(e) => e,
        Err(err) => {
            eprintln!("janght-serve: load engine failed: {err}");
            std::process::exit(1);
        }
    };

    install_signal_handlers();

    if cli.worker_mode {
        let code = run_worker_loop(engine, cli.rank, cli.world_size);
        std::process::exit(code);
    }

    let caps = *engine.caps();
    let engine_id = caps.engine_id_str();
    if let Err(err) = check_live_scaffold_guard(&engine_id, &cli.lib_path, cli.allow_scaffold) {
        eprintln!("janght-serve: {err}");
        drop(engine);
        std::process::exit(2);
    }

    let tokenizer = match &cli.tokenizer {
        Some(path) => match ModelTokenizer::from_file(Path::new(path)) {
            Ok(t) => t,
            Err(err) => {
                eprintln!("janght-serve: failed to load --tokenizer {path}: {err}");
                drop(engine);
                std::process::exit(1);
            }
        },
        None => {
            eprintln!("janght-serve: --tokenizer not provided; using builtin fallback tokenizer");
            ModelTokenizer::builtin_fallback()
        }
    };

    let api_key = resolve_api_key(cli.api_key.as_deref());
    let engine_arc = Arc::new(engine);
    let driver = EngineDriver::spawn(Arc::clone(&engine_arc));
    let state = ServerState::new_with_world(
        Arc::clone(&driver),
        tokenizer,
        cli.enable_vision,
        cli.allow_remote_bind,
        api_key,
        cli.model_name.clone(),
        cli.world_size,
    );

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("failed to build Tokio runtime");

    let max_conns = max_http_connections(caps.max_slots);
    let active_conns = Arc::new(AtomicUsize::new(0));

    rt.block_on(async {
        let listener = match TcpListener::bind(&cli.bind_addr).await {
            Ok(l) => l,
            Err(err) => {
                eprintln!("janght-serve: failed to bind {}: {err}", cli.bind_addr);
                driver.shutdown();
                std::process::exit(1);
            }
        };

        eprintln!(
            "janght-serve rank={}/{} listening on http://{} (engine={}, abi={}, features=0x{:x}, max_ctx={}, max_slots={}, tok_threads={}, glp={}, vision={}, ns=0x{:016x})",
            cli.rank,
            cli.world_size,
            cli.bind_addr,
            engine_id,
            caps.abi_version,
            caps.features,
            caps.max_ctx_len,
            caps.max_slots,
            configured_tok_threads(),
            caps.glp_enabled,
            caps.vision_active,
            caps.cache_namespace_id,
        );

        loop {
            if SHUTDOWN_FLAG.load(Ordering::Acquire) {
                break;
            }
            let accepted = tokio::time::timeout(Duration::from_millis(100), listener.accept()).await;
            let (mut socket, _) = match accepted {
                Ok(Ok(pair)) => pair,
                Ok(Err(_)) | Err(_) => continue,
            };
            let _ = socket.set_nodelay(true);

            let Some(guard) = HttpConnGuard::try_acquire(Arc::clone(&active_conns), max_conns) else {
                let body = "{\"error\":\"too many concurrent connections\"}";
                let resp = format!(
                    "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = write_all_deadline(&mut socket, resp.as_bytes(), Duration::from_millis(200)).await;
                continue;
            };

            let st = Arc::clone(&state);
            tokio::spawn(async move {
                let _conn_guard = guard;
                match read_http_request(&mut socket, MAX_REQ_BYTES, READ_TIMEOUT).await {
                    Ok(req) => handle_http_request(&st, &req, &mut socket).await,
                    Err(HttpReadError::EofOrIo) => {}
                    Err(HttpReadError::Timeout) => {
                        let _ = write_simple_error(&mut socket, 408, "request read timeout").await;
                    }
                    Err(HttpReadError::PayloadTooLarge) => {
                        let _ = write_simple_error(&mut socket, 413, "request payload too large").await;
                    }
                    Err(HttpReadError::BadRequest(msg)) => {
                        let _ = write_simple_error(&mut socket, 400, msg).await;
                    }
                }
            });
        }

        drop(listener);
        eprintln!(
            "janght-serve rank={} received shutdown signal; draining and closing engine cleanly",
            cli.rank
        );

        let drain_deadline = Instant::now() + Duration::from_secs(5);
        while active_conns.load(Ordering::Acquire) > 0 && Instant::now() < drain_deadline {
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    });

    driver.shutdown();
    drop(state);
    drop(driver);
    drop(engine_arc);
}
