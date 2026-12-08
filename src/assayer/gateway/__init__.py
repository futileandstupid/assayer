"""Public perimeter barrel for assayer.gateway PR publisher, CLI, stdio MCP, plugin, and sealer."""

from assayer.gateway.cli import run_assayer_cli
from assayer.gateway.github_pr import (
    GitHubPrReviewReceipt,
    GitHubPrReviewRequest,
    VaultSecretResolverFn,
    publish_github_pr_review,
    resolve_secret_uri_value,
)
from assayer.gateway.mcp_server import (
    SERVER_NAME,
    SERVER_VERSION,
    RoutingValidationResult,
    build_assayer_mcp_server,
    run_assayer_stdio_mcp,
)
from assayer.gateway.plugin_bundle import (
    ASSAYER_REPOSITORY_URL,
    PLUGIN_NAME,
    PluginInstallReceipt,
    install_assayer_plugin,
)
from assayer.gateway.sealer import (
    WorkspaceSealReceipt,
    seal_assayer_workspace,
)

__all__ = [
    "ASSAYER_REPOSITORY_URL",
    "PLUGIN_NAME",
    "SERVER_NAME",
    "SERVER_VERSION",
    "GitHubPrReviewReceipt",
    "GitHubPrReviewRequest",
    "PluginInstallReceipt",
    "RoutingValidationResult",
    "VaultSecretResolverFn",
    "WorkspaceSealReceipt",
    "build_assayer_mcp_server",
    "install_assayer_plugin",
    "publish_github_pr_review",
    "resolve_secret_uri_value",
    "run_assayer_cli",
    "run_assayer_stdio_mcp",
    "seal_assayer_workspace",
]
