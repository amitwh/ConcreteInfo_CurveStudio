"""The FastAPI application factory."""

import logging
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from curvestudio_api import API_PREFIX, __version__
from curvestudio_api.audit_worker import run_cross_validation_job
from curvestudio_api.autofit_worker import run_autofit_job
from curvestudio_api.db import make_engine, make_session_factory
from curvestudio_api.deps import (
    AUTH_ATTEMPTS_PER_MINUTE,
    AUTH_PER_IP_PER_MINUTE,
    ERROR_REPORTS_PER_HOUR,
    INSTALL_RECORDS_PER_HOUR,
    Context,
)
from curvestudio_api.errors import install_error_handlers
from curvestudio_api.fit_tools_worker import (
    run_advice_job,
    run_discernibility_job,
    run_simulation_job,
)
from curvestudio_api.housekeeping import Housekeeper
from curvestudio_api.import_worker import ImportWorker, import_process_main
from curvestudio_api.importer import ImportRunner, start_parser_parent
from curvestudio_api.jobs import JobManager
from curvestudio_api.logging_setup import LOGGER_NAME, configure_logging, get_logger
from curvestudio_api.middleware import BodyLimitMiddleware, RequestContextMiddleware
from curvestudio_api.migrations import upgrade_to_head
from curvestudio_api.modules import register_models
from curvestudio_api.modules.admin import router as admin
from curvestudio_api.modules.admin.requeststats import RequestStats
from curvestudio_api.modules.billing import router as billing
from curvestudio_api.modules.errors import router as error_events
from curvestudio_api.modules.errors.capture import (
    install_error_log_handler,
    set_default_error_capture_sink,
)
from curvestudio_api.modules.feedback import router as feedback
from curvestudio_api.modules.installs import router as installs
from curvestudio_api.ratelimit import DailyCap, SlidingWindowLimiter
from curvestudio_api.routers import auth, autofits, datasets, fits, oauth, system
from curvestudio_api.routers import stats as stat_routes
from curvestudio_api.security import JwtKeys
from curvestudio_api.settings import Settings, load_jwt_keys
from curvestudio_api.spa import mount_spa
from curvestudio_api.worker import JobWorker, run_fit_job

JSON_BODY_LIMIT = 8 * 1024 * 1024
MULTIPART_OVERHEAD = 1024 * 1024
_log = get_logger("app")


def create_app(
    settings: Settings | None = None,
    *,
    job_worker: JobWorker = run_fit_job,
    autofit_worker: JobWorker = run_autofit_job,
    audit_worker: JobWorker = run_cross_validation_job,
    discern_worker: JobWorker = run_discernibility_job,
    simulate_worker: JobWorker = run_simulation_job,
    advise_worker: JobWorker = run_advice_job,
    import_worker: ImportWorker = import_process_main,
) -> FastAPI:
    """Build the application.

    Production settings without JWT keys, or keys that do not parse or do not match, fail
    here, so a misconfigured deployment never starts serving. ``job_worker``,
    ``autofit_worker``, ``audit_worker``, the three fit-tool workers and ``import_worker``
    exist for tests; they must be top-level functions (they run in spawned processes).
    """
    register_models()
    settings = settings or Settings()
    configure_logging()
    private_pem, public_pem = load_jwt_keys(settings)
    if settings.env == "prod" and settings.require_email_verification and not settings.smtp_host:
        raise RuntimeError(
            "CURVESTUDIO_SMTP_HOST is required when email verification is enabled in prod"
        )
    engine = make_engine(settings)
    session_factory = make_session_factory(engine)
    # Errors the server captures itself go to this app's database; see modules/errors/capture.
    set_default_error_capture_sink(session_factory)
    install_error_log_handler(logging.getLogger(LOGGER_NAME))
    jobs = JobManager(
        session_factory,
        settings=settings,
        workers=settings.job_workers,
        timeout_s=settings.job_timeout_s,
        grace_s=settings.job_grace_s,
        max_result_bytes=settings.job_max_result_bytes,
        queue_max=settings.job_queue_max,
        worker=job_worker,
        autofit_worker=autofit_worker,
        audit_worker=audit_worker,
        discern_worker=discern_worker,
        simulate_worker=simulate_worker,
        advise_worker=advise_worker,
        autofit_timeout_s=settings.autofit_timeout_s,
        worker_max_jobs=settings.job_worker_max_jobs,
        worker_memory_mb=settings.job_worker_memory_mb,
    )
    # What the middleware counts per route; the housekeeper empties it into the day's rows.
    stats = RequestStats()
    housekeeper = Housekeeper(
        session_factory, settings.housekeeping_interval_s, settings=settings, stats=stats
    )
    context = Context(
        settings=settings,
        engine=engine,
        session_factory=session_factory,
        keys=JwtKeys(private_pem, public_pem),
        jobs=jobs,
        auth_limiter=SlidingWindowLimiter(AUTH_ATTEMPTS_PER_MINUTE),
        ip_limiter=SlidingWindowLimiter(AUTH_PER_IP_PER_MINUTE),
        install_limiter=SlidingWindowLimiter(INSTALL_RECORDS_PER_HOUR, 3600.0),
        error_limiter=SlidingWindowLimiter(ERROR_REPORTS_PER_HOUR, 3600.0),
        imports=ImportRunner(
            concurrency=settings.import_concurrency,
            timeout_s=settings.import_timeout_s,
            memory_mb=settings.import_memory_mb,
            # One message carries the fit's and the table's payload, so the cap has to cover
            # the two together: its floor triples to leave room for the table (a spreadsheet
            # may expand to 100 MiB once read).
            max_payload_bytes=max(192 * 1024 * 1024, settings.max_rows * 100),
            worker=import_worker,
        ),
        failed_logins=DailyCap(),
        stats=stats,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        upgrade_to_head(engine)
        jobs.start()
        # The parser forkserver imports the parsing stack for its children; that second of
        # start-up runs beside the rest of start-up, off the first upload's path.
        threading.Thread(
            target=start_parser_parent, name="curvestudio-parser-parent", daemon=True
        ).start()
        housekeeper.start()
        _log.info("started", extra={"fields": {"env": settings.env, "version": __version__}})
        try:
            yield
        finally:
            housekeeper.stop()
            jobs.stop()
            engine.dispose()

    app = FastAPI(
        title="CurveStudio API",
        version=__version__,
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=f"{API_PREFIX}/openapi.json" if settings.env != "prod" else None,
    )
    app.state.ctx = context
    install_error_handlers(app)

    api = APIRouter(prefix=API_PREFIX)
    for module in (
        system,
        auth,
        oauth,
        datasets,
        fits,
        autofits,
        stat_routes,
        installs,
        billing,
        feedback,
        error_events,
        admin,
    ):
        api.include_router(module.router)
    app.include_router(api)
    if settings.web_dist is not None:
        mount_spa(app, settings.web_dist)

    # Innermost first: the last one added is the outermost layer.
    app.add_middleware(
        BodyLimitMiddleware,
        default_limit=JSON_BODY_LIMIT,
        upload_limit=settings.max_upload_bytes + MULTIPART_OVERHEAD,
        upload_path=f"{API_PREFIX}/datasets",
        path_limits={f"{API_PREFIX}/installs": 2048, f"{API_PREFIX}/errors": 65_536},
    )
    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
            allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
            expose_headers=["X-Request-ID", "Retry-After"],
            allow_credentials=False,
        )
    app.add_middleware(RequestContextMiddleware, hsts=settings.env == "prod")
    return app


__all__ = ["create_app"]
