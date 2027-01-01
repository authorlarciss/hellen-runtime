"""CLI: поднять sidecar и напечатать URL для shell."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import signal
import sys
from pathlib import Path
from typing import Any

from hellen_agora.psi.contracts.beta import ArchiveId, is_reserved_archive_id

from hellen_runtime.dsh_import import DSHImportError, import_dsh
from hellen_runtime.runtime import Runtime, RuntimeInfo


def _default_data_dir() -> Path:
    base = os.environ.get("XDG_DATA_HOME")
    root = Path(base) if base else Path.home() / ".local" / "share"
    return root / "hellen"


_CLI_UNSET = object()


def _parse_archive_id_cli(raw: str) -> str:
    try:
        parsed = ArchiveId.parse(raw)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError("archive_id must be a valid archive id") from error
    if is_reserved_archive_id(parsed):
        raise argparse.ArgumentTypeError(
            f"archive_id {str(parsed)!r} is reserved for the system catalog archive"
        )
    return str(parsed)


def _parse_shell_mode_cli(raw: str) -> str:
    text = raw.strip().lower().replace("_", "-")
    aliases = {
        "read-only": "read-only",
        "readonly": "read-only",
        "workspace-write": "workspace-write",
        "workspace": "workspace-write",
        "danger-full-access": "danger-full-access",
        "danger": "danger-full-access",
    }
    if text in aliases:
        return aliases[text]
    raise argparse.ArgumentTypeError(
        "shell mode must be read-only, workspace-write, or danger-full-access"
    )


def _parse_shell_sandbox_cli(raw: str) -> str:
    text = raw.strip().lower() or "off"
    if text in {"off", "none", "false", "0"}:
        return "off"
    if text == "bwrap":
        return "bwrap"
    raise argparse.ArgumentTypeError("shell_sandbox must be 'off' or 'bwrap'")


def _parse_vector_index_cli(raw: str) -> Path | None:
    text = raw.strip()
    if text.lower() in {"none", "null", "off"}:
        return None
    if not text:
        raise argparse.ArgumentTypeError("vector-index must be a path or 'none'")
    return Path(text).expanduser()


def _parse_hnsw_index_cli(raw: str) -> Path | None:
    text = raw.strip()
    if text.lower() in {"none", "null", "off"}:
        return None
    if not text:
        raise argparse.ArgumentTypeError("hnsw-index must be a path or 'none'")
    return Path(text).expanduser()


def _parse_text_index_cli(raw: str) -> Path | None:
    text = raw.strip()
    if text.lower() in {"none", "null", "off"}:
        return None
    if not text:
        raise argparse.ArgumentTypeError("text-index must be a path or 'none'")
    return Path(text).expanduser()


def _parse_max_result_tokens_cli(raw: str) -> int | None:
    text = raw.strip()
    if text.lower() in {"none", "null", "off"}:
        return None
    try:
        value = int(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "max_result_tokens must be a positive integer or None"
        ) from error
    if value < 1:
        raise argparse.ArgumentTypeError("max_result_tokens must be a positive integer or None")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hellen-runtime")
    parser.add_argument("--data-dir", type=Path, default=_default_data_dir())
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument(
        "--archive-id",
        dest="archive_id",
        type=_parse_archive_id_cli,
        default=_CLI_UNSET,
        metavar="ID",
        help="runtime session archive id (default legacy; not hellen.catalog)",
    )
    parser.add_argument(
        "--vector-index",
        dest="vector_index_path",
        type=_parse_vector_index_cli,
        default=_CLI_UNSET,
        metavar="PATH|none",
        help="optional persistent SQLite vector index path (default none)",
    )
    parser.add_argument(
        "--hnsw-index",
        dest="hnsw_index_path",
        type=_parse_hnsw_index_cli,
        default=_CLI_UNSET,
        metavar="PATH|none",
        help="optional persistent HNSW vector index directory path (default none)",
    )
    parser.add_argument(
        "--text-index",
        dest="text_index_path",
        type=_parse_text_index_cli,
        default=_CLI_UNSET,
        metavar="PATH|none",
        help="optional persistent SQLite FTS text index path (default none)",
    )
    parser.add_argument(
        "--description-model",
        default=None,
        help="opt-in tool description model (provider/model or model key)",
    )
    parser.add_argument("--description-max-chars", type=int, default=None)
    parser.add_argument("--description-timeout", type=float, default=None)
    parser.add_argument(
        "--dyn-summary-model",
        default=None,
        help="opt-in auto dyn summary model key or 'on'",
    )
    parser.add_argument("--dyn-summary-max-chars", type=int, default=None)
    parser.add_argument("--dyn-summary-timeout", type=float, default=None)
    parser.add_argument(
        "--max-result-tokens",
        type=_parse_max_result_tokens_cli,
        default=_CLI_UNSET,
        metavar="N|none",
        help="tool result token budget (default 4000; none/off disables)",
    )
    parser.add_argument(
        "--shell-sandbox",
        type=_parse_shell_sandbox_cli,
        default=_CLI_UNSET,
        metavar="off|bwrap",
        help="opt-in shell.exec sandbox (default off)",
    )
    parser.add_argument(
        "--shell-root",
        type=Path,
        default=None,
        help="optional workspace root for shell.exec",
    )
    parser.add_argument(
        "--shell-mode",
        "--shell-sandbox-mode",
        dest="shell_sandbox_mode",
        type=_parse_shell_mode_cli,
        default=_CLI_UNSET,
        metavar="read-only|workspace-write|danger-full-access",
        help="shell sandbox mode (default workspace-write)",
    )
    parser.add_argument(
        "--shell-allow-danger-full-access",
        dest="shell_allow_danger_full_access",
        action="store_true",
        default=_CLI_UNSET,
        help="explicit opt-in for danger-full-access shell mode (default false)",
    )
    parser.add_argument(
        "--no-shell-allow-danger-full-access",
        dest="shell_allow_danger_full_access",
        action="store_false",
        default=_CLI_UNSET,
        help="explicitly deny danger-full-access shell mode",
    )
    parser.add_argument(
        "--shell-rlimits",
        default=_CLI_UNSET,
        metavar="JSON",
        help="shell rlimits JSON object (cpu/as/nproc/nofile)",
    )
    parser.add_argument(
        "--tool-audit-log",
        "--audit-log",
        dest="tool_audit_log",
        type=Path,
        default=None,
        help="opt-in durable JSONL tool audit log path",
    )
    parser.add_argument(
        "--web-allowed-hosts",
        "--web-fetch-allowed-hosts",
        dest="web_allowed_hosts",
        default=None,
        help="opt-in web.fetch comma-list or list of allowed hosts",
    )
    parser.add_argument(
        "--web-blocked-hosts",
        "--web-fetch-blocked-hosts",
        dest="web_blocked_hosts",
        default=None,
        help="optional web.fetch comma-list of blocked hosts",
    )
    parser.add_argument(
        "--web-max-bytes",
        "--web-fetch-max-bytes",
        dest="web_max_bytes",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--web-timeout",
        "--web-fetch-timeout",
        dest="web_timeout",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--lsp-config",
        "--lsp-server",
        dest="lsp_config",
        default=_CLI_UNSET,
        metavar="JSON|PATH",
        help="opt-in single stdio LSP server config (JSON or file path)",
    )
    parser.add_argument("--tool-audit-max-bytes", type=int, default=None)
    parser.add_argument("--tool-audit-max-files", type=int, default=None)
    return parser


def _import_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hellen-runtime import-dsh")
    parser.add_argument("path", type=Path, help="path to session.v4.jsonl.zstd")
    parser.add_argument("--data-dir", type=Path, default=_default_data_dir())
    parser.add_argument("--role", default=None)
    parser.add_argument("--cwd", default=None)
    parser.add_argument("--project", default=None)
    parser.add_argument(
        "--with-reasoning",
        action="store_true",
        help="save DSH reasoning blocks as separate tool steps",
    )
    return parser


def ready_payload(info: RuntimeInfo) -> dict[str, object]:
    """Additive ready JSON; старые url/token/data_dir сохранены."""
    browser_domains_raw = info.browser.get("allowed_domains", [])
    browser_domains = list(browser_domains_raw) if isinstance(browser_domains_raw, list) else []
    mcp_servers_raw = info.mcp.get("servers", [])
    mcp_servers = list(mcp_servers_raw) if isinstance(mcp_servers_raw, list) else []
    return {
        "url": info.url,
        "token": info.token,
        "data_dir": str(info.data_dir),
        "api_url": info.api_url,
        "instance_id": info.instance_id,
        "api_version": info.api_version,
        "capabilities": list(info.capabilities),
        "models": list(info.models),
        "tools": list(info.tools),
        "tool_plugins": dict(info.tool_plugins),
        "available_archive_types": dict(info.available_archive_types),
        "max_agent_depth": info.max_agent_depth,
        "max_invocation_hops": info.max_invocation_hops,
        "max_result_tokens": info.max_result_tokens,
        "shell_sandbox": info.shell_sandbox,
        "shell_root": info.shell_root,
        "shell_mode": info.shell_mode,
        "shell_sandbox_mode": info.shell_sandbox_mode,
        "shell_allow_danger_full_access": info.shell_allow_danger_full_access,
        "shell_rlimits": dict(info.shell_rlimits),
        "shell_jobs": dict(info.shell_jobs),
        "shell_tools": list(info.shell_tools),
        "shell_jobs_api": dict(info.shell_jobs_api),
        "shell": dict(info.shell),
        "browser": dict(info.browser),
        "browser_enabled": bool(info.browser.get("enabled", False)),
        "desktop": dict(info.desktop),
        "desktop_enabled": bool(info.desktop.get("enabled", False)),
        "desktop_backend": info.desktop_backend,
        "browser_allowed_domains": browser_domains,
        "browser_allow_private": bool(info.browser.get("allow_private", False)),
        "web_fetch": dict(info.web_fetch),
        "web_fetch_enabled": bool(info.web_fetch.get("enabled", False)),
        "web_fetch_allowed_hosts": list(info.web_fetch_allowed_hosts),
        "web_fetch_blocked_hosts": list(info.web_fetch_blocked_hosts),
        "spill": dict(info.spill),
        "spill_enabled": info.spill_enabled,
        "mcp": dict(info.mcp),
        "mcp_enabled": bool(info.mcp.get("enabled", False)),
        "mcp_servers": mcp_servers,
        "lsp": dict(info.lsp),
        "lsp_enabled": bool(info.lsp.get("enabled", False)),
        "lsp_server": info.lsp_server,
        "archives": dict(info.archives),
        "archive_catalog": dict(info.archive_catalog),
        "vector_index": dict(info.vector_index),
        "text_index": dict(info.text_index),
        "embedding": dict(info.embedding),
        "tool_audit": dict(info.tool_audit),
        "audit": dict(info.audit),
        "tool_audit_log": info.tool_audit_log,
        "tool_audit_enabled": info.tool_audit_enabled,
        "description_generator": dict(info.description_generator),
        "dyn_generator": dict(info.dyn_generator),
        "dyn_summary_generator": dict(info.dyn_summary_generator),
        "dyn_summary": dict(info.dyn_summary),
        "agents_wait": dict(info.agents_wait),
        "agents": dict(info.agents),
        "blobs": dict(info.blobs),
    }


async def _run(namespace: argparse.Namespace) -> int:
    runtime_kwargs: dict[str, Any] = {
        "host": namespace.host,
        "description_model": namespace.description_model,
        "description_max_chars": namespace.description_max_chars,
        "description_timeout": namespace.description_timeout,
        "dyn_summary_model": namespace.dyn_summary_model,
        "dyn_summary_max_chars": namespace.dyn_summary_max_chars,
        "dyn_summary_timeout": namespace.dyn_summary_timeout,
        "shell_root": namespace.shell_root,
        "tool_audit_max_bytes": namespace.tool_audit_max_bytes,
        "tool_audit_max_files": namespace.tool_audit_max_files,
    }
    if namespace.tool_audit_log is not None:
        runtime_kwargs["tool_audit_log"] = namespace.tool_audit_log
    max_tokens = getattr(namespace, "max_result_tokens", _CLI_UNSET)
    if max_tokens is None or isinstance(max_tokens, int):
        runtime_kwargs["max_result_tokens"] = max_tokens
    archive_id = getattr(namespace, "archive_id", _CLI_UNSET)
    if archive_id is not _CLI_UNSET:
        runtime_kwargs["archive_id"] = archive_id
    vector_index_path = getattr(namespace, "vector_index_path", _CLI_UNSET)
    if vector_index_path is not _CLI_UNSET:
        runtime_kwargs["vector_index_path"] = vector_index_path
    hnsw_index_path = getattr(namespace, "hnsw_index_path", _CLI_UNSET)
    if hnsw_index_path is not _CLI_UNSET:
        runtime_kwargs["hnsw_index_path"] = hnsw_index_path
    text_index_path = getattr(namespace, "text_index_path", _CLI_UNSET)
    if text_index_path is not _CLI_UNSET:
        runtime_kwargs["text_index_path"] = text_index_path
    shell_sandbox = getattr(namespace, "shell_sandbox", _CLI_UNSET)
    if shell_sandbox is None or isinstance(shell_sandbox, str):
        runtime_kwargs["shell_sandbox"] = shell_sandbox
    shell_mode = getattr(namespace, "shell_sandbox_mode", _CLI_UNSET)
    if shell_mode is not _CLI_UNSET:
        runtime_kwargs["shell_sandbox_mode"] = shell_mode
    shell_danger = getattr(namespace, "shell_allow_danger_full_access", _CLI_UNSET)
    if isinstance(shell_danger, bool):
        runtime_kwargs["shell_allow_danger_full_access"] = shell_danger
    shell_rlimits = getattr(namespace, "shell_rlimits", _CLI_UNSET)
    if shell_rlimits is not _CLI_UNSET:
        runtime_kwargs["shell_rlimits"] = shell_rlimits
    lsp_config_value = getattr(namespace, "lsp_config", _CLI_UNSET)
    if lsp_config_value is not _CLI_UNSET:
        runtime_kwargs["lsp_config"] = lsp_config_value
    for web_key in ("web_allowed_hosts", "web_blocked_hosts", "web_max_bytes", "web_timeout"):
        web_value = getattr(namespace, web_key, None)
        if web_value is not None:
            runtime_kwargs[web_key] = web_value
    runtime = Runtime(namespace.data_dir, **runtime_kwargs)
    info = await runtime.start()
    print(json.dumps(ready_payload(info)), flush=True)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, stop.set)
    try:
        await stop.wait()
    finally:
        runtime.stop()
    return 0


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "import-dsh":
        import_namespace = _import_parser().parse_args(args[1:])
        try:
            result = asyncio.run(
                import_dsh(
                    import_namespace.path,
                    import_namespace.data_dir,
                    role=import_namespace.role,
                    cwd=import_namespace.cwd,
                    project=import_namespace.project,
                    with_reasoning=import_namespace.with_reasoning,
                )
            )
        except (DSHImportError, OSError) as error:
            print(f"hellen-runtime import-dsh: {error}", file=sys.stderr)
            return 2
        print(json.dumps(result.to_dict(), ensure_ascii=False), flush=True)
        return 0
    namespace = _parser().parse_args(args)
    try:
        return asyncio.run(_run(namespace))
    except ValueError as error:
        print(f"hellen-runtime: configuration error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
