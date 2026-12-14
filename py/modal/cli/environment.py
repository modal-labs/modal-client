# Copyright Modal Labs 2023
import json as json_mod
import warnings

import click
import rich
from click import UsageError
from rich.box import SIMPLE_HEAD
from rich.table import Column, Table
from rich.text import Text

from modal import environments
from modal._environments import _Environment
from modal._utils.async_utils import synchronizer
from modal._utils.deprecation import deprecation_warning
from modal._utils.display_utils import pretty_decimal
from modal._utils.name_utils import check_environment_name
from modal._utils.time_utils import format_interval, timestamp_to_localized_str
from modal.cli.billing import DATE_HELP, _validate_and_parse_interval
from modal.cli.utils import _col_name_to_json_key, confirm_or_suggest_yes, display_table, yes_option
from modal.config import config
from modal.environments import Environment
from modal.exception import DeprecationError, InvalidError
from modal.output import OutputManager
from modal_proto import api_pb2

from ._help import ModalGroup

ENVIRONMENT_HELP_TEXT = """Create and interact with Environments.

Environments are sub-divisions of Workspaces, allowing you to deploy the same App
in different namespaces. Each Environment has their own set of Secrets and any
lookups performed from an App in an Environment will by default look for entities
in the same Environment.

Typical use cases for Environments include having one for development and one for
production, to prevent overwriting production Apps when developing new features
while still being able to deploy changes to a live Environment.
"""

environment_cli = ModalGroup(name="environment", help=ENVIRONMENT_HELP_TEXT)


class RenderableBool(Text):
    def __init__(self, value: bool):
        self.value = value

    def __rich__(self):
        return repr(self.value)


@environment_cli.command("list", panel="Management", help="List all Environments in the current Workspace.")
@click.option("--json", is_flag=True, default=False)
def list_(json: bool = False):
    envs = environments.list_environments()

    # determine which environment is currently active, prioritizing the local default
    # over the server default
    active_env = config.get("environment") or ""
    for env in envs:
        if env.default is True and not active_env:
            active_env = env.name

    if json:
        columns = [
            Column("name"),
            Column("id"),
            Column("created_at"),
            Column("type"),  # either None, "restricted", or "modal-administered"
            Column("default_member_role"),  # set iff type is not None
            Column("web_suffix"),
            Column("image_builder_version"),
            Column("max_concurrent_containers"),
            Column("max_concurrent_gpus"),
            Column("allow_unauthenticated_resources"),
            Column("active"),
        ]
    else:
        columns = [
            Column("  Name"),
            Column("ID"),
            Column("Created At"),
        ]

    table_data: list[list[Text | str | bool | None]] = []
    active_env_id: str | None = None
    for item in envs:
        is_active = item.name == active_env
        if is_active:
            active_env_id = item.environment_id

        created_at = timestamp_to_localized_str(item.created_at, isotz=json)

        name_rendered = f"• {item.name}" if is_active else f"  {item.name}"
        style = "bold green" if is_active else "bright_black"

        if json:
            table_data.append(
                [
                    item.name,
                    item.environment_id,
                    created_at,
                    "modal-administered"
                    if item.environment_type == api_pb2.ENVIRONMENT_TYPE_MODAL_ADMINISTERED
                    else "restricted"
                    if item.is_managed
                    else None,
                    item.default_member_role_str if item.HasField("default_member_role_str") else None,
                    item.webhook_suffix,
                    item.image_builder_version if item.HasField("image_builder_version") else None,
                    str(item.max_concurrent_tasks) if item.max_concurrent_tasks > 0 else None,
                    str(item.max_concurrent_gpus) if item.max_concurrent_gpus > 0 else None,
                    not item.block_unauthenticated_resources,
                    is_active,
                ]
            )
        else:
            table_data.append(
                [
                    Text(name_rendered, style=style),
                    Text(item.environment_id, style=style),
                    Text(created_at or "", style=style),
                ]
            )

    table_data.sort(key=lambda row: str(row[1]).lower() if str(row[1]) != active_env_id else "")

    display_table(
        columns,
        table_data,
        json=json,
        table_box=SIMPLE_HEAD,
    )


@environment_cli.command(
    "create", panel="Management", help="Create a new Environment in the current Workspace.", no_args_is_help=True
)
@click.argument("name")
@click.option("--restricted", is_flag=True, default=False, help="Enable RBAC restrictions on the new Environment.")
@click.option(
    "--default-role",
    type=str,
    default=None,
    help="Default member Role for the Restricted Environment",
)
@click.option("--public", is_flag=True, default=False, hidden=True)
def create(
    name: str,
    restricted: bool = False,
    default_role: str | None = None,
    public: bool = False,
):
    check_environment_name(name, allow_periods=False)
    Environment.objects.create(
        name,
        restricted=restricted,
        default_role=default_role,
        experimental_options={"is_public": public},
    )
    prefix = "Public " if public else "Restricted " if restricted else ""
    rich.print(f"[green]✓[/green] {prefix}Environment created: {name}")


ENVIRONMENT_DELETE_HELP = """Delete an Environment in the current Workspace.

Deletes all Apps in the selected Environment and deletes the Environment irrevocably.
"""


@environment_cli.command("update", panel="Management", help="Update Environment-level settings.", no_args_is_help=True)
@click.argument("current_name")
@click.option("--set-name", default=None, help="New name of the Environment.")
@click.option("--set-web-suffix", default=None, help="New web suffix of the Environment (empty string is no suffix).")
@click.option(
    "--set-image-builder-version",
    default=None,
    help="New image builder version of the Environment (empty string uses the Workspace default).",
)
def update(
    current_name: str,
    set_name: str | None = None,
    set_web_suffix: str | None = None,
    set_image_builder_version: str | None = None,
):
    if set_name is None and set_web_suffix is None and set_image_builder_version is None:
        raise UsageError(
            "You need to set at least one new property"
            " (using --set-name, --set-web-suffix, or --set-image-builder-version)"
        )

    if set_name and set_name != current_name:
        check_environment_name(set_name, allow_periods=False)

    environments.update_environment(
        current_name,
        new_name=set_name,
        new_web_suffix=set_web_suffix,
        new_image_builder_version=set_image_builder_version,
    )
    rich.print("[green]✓[/green] Environment updated")


@environment_cli.command("delete", panel="Management", help=ENVIRONMENT_DELETE_HELP, no_args_is_help=True)
@click.argument("name")
@yes_option
def delete(
    name: str,
    *,
    yes: bool = False,
):
    if not yes:
        # Check if the environment exists before confirming the deletion
        Environment.from_name(name).hydrate()
        message = (
            f"Are you sure you want to irrevocably delete the environment '{name}' and"
            " all its associated Apps, Secrets, Volumes, Dicts and Queues?"
        )
        confirm_or_suggest_yes(message)

    Environment.objects.delete(name)
    rich.print(f"[green]✓[/green] Environment deleted: {name}")


service_user_option = click.option(
    "--service-user", is_flag=True, default=False, help="Treat PRINCIPAL as the name of a service user"
)


def _non_empty_role_callback(ctx: click.Context, param: click.Parameter, value: str) -> str:
    if not value:
        raise click.BadParameter("must not be empty")
    return value


role_option = click.option(
    "--role",
    required=True,
    callback=_non_empty_role_callback,
    help="Role to assign: 'contributor', 'viewer', 'no-access', or the name of a custom role",
)


def _render_roles_list(environment: str, json: bool, exclude_default: bool = False) -> None:
    roles = Environment.from_name(environment).roles.list(exclude_default=exclude_default)
    if json:
        # Mirror the API output shape: a nested dict keyed by users / service_users.
        OutputManager.get().print_json(json_mod.dumps(roles))
        return
    rows = []
    for name, role in roles.get("users", {}).items():
        rows.append([name, role])
    for name, role in roles.get("service_users", {}).items():
        rows.append([f"{name} (service user)", role])
    rows = sorted(rows, key=lambda x: x[0])
    display_table(["name", "role"], rows)


def _apply_role_update(environment: str, principal: str, role: str, service_user: bool) -> None:
    env = Environment.from_name(environment)
    if service_user:
        env.roles.update(service_users={principal: role})
    else:
        env.roles.update(users={principal: role})
    kind = "service user" if service_user else "user"
    rich.print(f"[green]✓[/green] Set {kind} {principal!r} to role {role!r} in environment {environment!r}")


def _apply_role_remove(environment: str, principal: str, service_user: bool) -> None:
    env = Environment.from_name(environment)
    # `remove` only lives on the deprecated `members` manager, which warns. The caller (a
    # deprecated `members` command) has already warned, so suppress the redundant SDK warning.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationError)
        if service_user:
            env.members.remove(service_users=[principal])
        else:
            env.members.remove(users=[principal])
    kind = "service user" if service_user else "user"
    rich.print(f"[green]✓[/green] Removed {kind} {principal!r} from environment {environment!r}")


ROLES_HELP_TEXT = """Manage the Environment Roles of users and service users.

An Environment Role is 'contributor' (read-write), 'viewer' (read-only), 'no-access',
or a custom role defined in the Workspace, and dictates access to Environments. See
https://modal.com/docs/guide/rbac for details on which principals can be assigned
which roles.
"""

roles_cli = ModalGroup(name="roles", help=ROLES_HELP_TEXT)
environment_cli.add_command(roles_cli, panel="Management")


@roles_cli.command("list", help="List the roles of each user and service user in an Environment.", no_args_is_help=True)
@click.argument("environment")
@click.option(
    "--exclude-default",
    is_flag=True,
    default=False,
    help="Only list roles that are directly assigned",
)
@click.option("--json", is_flag=True, default=False)
def roles_list(environment: str, json: bool = False, exclude_default: bool = False):
    _render_roles_list(environment, json, exclude_default=exclude_default)


@roles_cli.command("update", help="Update a user's or service user's role in an Environment.", no_args_is_help=True)
@click.argument("environment")
@click.argument("principal")
@role_option
@service_user_option
def roles_update(environment: str, principal: str, role: str, service_user: bool = False):
    _apply_role_update(environment, principal, role, service_user)


# The deprecated `members` command group keeps working for existing automation, but is hidden
# from `--help` so it is not discoverable. Each subcommand warns with its own guidance.
members_cli = ModalGroup(name="members", help="[Deprecated] Use `modal environment roles`.", hidden=True)
environment_cli.add_command(members_cli)


@members_cli.command("list", help="[Deprecated] Use `modal environment roles list`", no_args_is_help=True)
@click.argument("environment")
@click.option("--json", is_flag=True, default=False)
def members_list(environment: str, json: bool = False):
    deprecation_warning(
        (2026, 7, 23),
        "`modal environment members list` is deprecated; use `modal environment roles list`.",
        show_source=False,
    )
    _render_roles_list(environment, json)


@members_cli.command("update", help="[Deprecated] Use `modal environment roles update`", no_args_is_help=True)
@click.argument("environment")
@click.argument("principal")
@role_option
@service_user_option
def members_update(environment: str, principal: str, role: str, service_user: bool = False):
    deprecation_warning(
        (2026, 7, 23),
        "`modal environment members update` is deprecated; use `modal environment roles update`.",
        show_source=False,
    )
    _apply_role_update(environment, principal, role, service_user)


@members_cli.command("remove", help="[Deprecated] Use `modal environment roles update`", no_args_is_help=True)
@click.argument("environment")
@click.argument("principal")
@service_user_option
def members_remove(environment: str, principal: str, service_user: bool = False):
    deprecation_warning(
        (2026, 7, 23),
        "`modal environment members remove` is deprecated; assign a role "
        "(e.g. `--role no-access`) with `modal environment roles update` instead.",
        show_source=False,
    )
    _apply_role_remove(environment, principal, service_user)


billing_cli = ModalGroup(name="billing", help="View billing and usage info for the given Environment.")
environment_cli.add_command(billing_cli, panel="Inspection")


@billing_cli.command("summary")
@click.argument(
    "environment_name",
    required=False,
    default=None,
)
@click.option(
    "--for",
    "for_",
    default=None,
    type=str,
    help=('What cycle to show a summary for. Accepts: "this month", "last month", and ISO 8601 months ("YYYY-MM").'),
)
@click.option("--json", "json", is_flag=True, default=False, help="Output as JSON.")
@synchronizer.create_blocking
async def environment_billing_summary(
    environment_name: str | None,
    for_: str | None,
    json: bool,
):
    """Generate a billing summary for the specified Environment.

    If no argument for `environment_name` is passed, the method returns a summary for the default
    Environment.

    The summary range can be provided by setting `--for` (e.g `--for 'last month'`). If not
    provided, `--for` defaults to "this month".

    Summaries are provided for single month intervals (aligned to the month boundary) only. To see
    summaries for longer intervals, call `summary` for each month in the interval.

    This command provides a CLI frontend for the
    [`Environment.billing.summary`](https://modal.com/docs/sdk/py/latest/Environment#billingsummary)
    API.

    Examples:

    ```bash
    modal environment billing summary # defaults to --for "this month"

    modal environment billing summary --for "last month" test_env

    modal environment billing summary --for 2026-01
    ```

    """

    # If called with no arguments, we default to the current billing cycle
    if for_ is None:
        for_ = "this month"

    if environment_name is None:
        env = _Environment.from_context()
    else:
        env = _Environment.from_name(environment_name)

    try:
        summary = await env.billing.summary(cycle=for_)
    except (ValueError, InvalidError) as exc:
        raise click.UsageError(str(exc))

    output = OutputManager.get()

    if json:
        output.print_json(
            json_mod.dumps(
                {
                    "metered_cost": str(summary.metered_cost),
                    "metered_cost_breakdown": {
                        _col_name_to_json_key(k): str(v) for k, v in summary.metered_cost_breakdown.items()
                    },
                }
            )
        )

        return

    # Calling .summary hydrates `env` so this is safe
    output.print(
        Text("Displaying billing summary for environment: ", style="dim italic")
        + Text(str(env.name), style="dim italic green"),
    )

    t = Table(show_header=False, box=SIMPLE_HEAD)

    t.add_row(Text("Metered Cost:"), Text(pretty_decimal(summary.metered_cost), justify="right"))
    for k, v in sorted(summary.metered_cost_breakdown.items(), key=lambda pair: -pair[1]):
        if v == 0:
            continue

        t.add_row(Text(f"  {k}:", style="dim"), Text(pretty_decimal(v), style="dim", justify="right"))

    output.print(t)


@billing_cli.command("report", no_args_is_help=True)
@click.argument(
    "environment_name",
    required=False,
    default=None,
)
@click.option("--start", default=None, help=f"Start date. {DATE_HELP}")
@click.option("--end", default=None, help=f"End date. {DATE_HELP} Defaults to now.")
@click.option(
    "--for",
    "for_",
    default=None,
    help="Convenience range: today, yesterday, this week, last week, this month, last month.",
)
@click.option("-r", "--resolution", default="d", help="Time resolution: 'd' (daily) or 'h' (hourly).")
@click.option(
    "--tz",
    default=None,
    help="Timezone for date interpretation: 'local', offset (5, -4, +05:30), or IANA name. Requires hourly resolution.",
)
@click.option("-t", "--tag-names", default=None, help="Comma-separated list of tag names to include.")
@click.option("--show-resources", is_flag=True, default=False, help="Further break down usage by resource type.")
@click.option("--json", "json", is_flag=True, default=False, help="Output as JSON.")
@click.option("--csv", "csv", is_flag=True, default=False, help="Output as CSV.")
@synchronizer.create_blocking
async def environment_billing_report(
    environment_name: str | None,
    start: str | None,
    end: str | None,
    for_: str | None,
    resolution: str,
    tz: str | None,
    tag_names: str | None,
    show_resources: bool,
    json: bool,
    csv: bool,
):
    """Generate a billing report for the specified Environment.

    The report range can be provided by setting `--start` / `--end` dates (`--end` defaults to 'now')
    or by requesting a date range using `--for` (e.g., `--for today`, `--for 'last month'`).

    This command provides a CLI frontend for the
    [`Environment.billing.report`](https://modal.com/docs/sdk/py/latest/Environment#billingreport)
    API.

    Note that, as with the API, the start date is inclusive and the end date is exclusive.
    Data will be reported for full intervals only. Using `--for` is a convenient way to define a
    complete interval.

    In addition, the `--show-resources` option further breaks the cost in each bucket by the resource
    that generated it (CPU, Memory, specific GPU types, etc.). Note that the specific resource types
    included in the report are subject to change as Modal's billing model evolves.

    Examples:

    ```bash
    modal environment billing report --start 2025-12-01 --end 2026-01-01

    modal environment billing report --for "last month" --tag-names team,project

    modal environment billing report test_env --for today --resolution h

    modal environment billing report test_env --for "this month" --show-resources

    modal environment billing report prod_env --for yesterday -r h --tz local

    modal environment billing report main_env --for "last month" --csv > report.csv

    modal environment billing report main_env --start 2025-12-01 --json > report.json
    ```

    """
    if json and csv:
        raise click.UsageError("--json and --csv are mutually exclusive")

    interval = _validate_and_parse_interval(start=start, end=end, for_=for_, tz=tz, resolution=resolution)

    tags = [t.strip() for t in tag_names.split(",")] if tag_names else None

    if environment_name is None:
        env = _Environment.from_context()
    else:
        env = _Environment.from_name(environment_name)

    rows_data = await env.billing.report(
        start=interval.start,
        end=interval.end,
        resolution=resolution,
        tag_names=tags,
    )

    columns = [
        "Object ID",
        "Description",
        "Environment",
        "Interval Start",
        *(["Resource"] if show_resources else []),
        "Cost",
        *(["Tags"] if tags else []),
    ]

    rows = []
    for item in rows_data:
        row_base = [
            item.object_id,
            item.description,
            item.environment_name,
            format_interval(
                item.interval_start,
                tz=interval.tz,
                isoformat=json or csv,
                show_date_only=resolution == "d",
            ),
        ]

        row_set: list[list[str]] = []
        if show_resources:
            for resource, cost in item.cost_by_resource.items():
                row_set.append([*row_base, resource, str(cost)])
        else:
            row_set.append([*row_base, str(item.cost)])

        if tags:
            for row in row_set:
                row.append(json_mod.dumps(item.tags))

        rows.extend(row_set)

    display_table(columns, rows, json=json, csv=csv)
