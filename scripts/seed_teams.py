"""Create a team. By default the demo team: alice proposes and runs the team, bob
approves, carol only looks.

    uv run python scripts/seed_teams.py
    uv run python scripts/seed_teams.py --name Ops --admin dana --member erin=analyst --member fay=approver,viewer

Run scripts/seed_users.py first: members need accounts. The admin's team is created
first; then the admin adds every other member through the same permission check and
audit log the app uses. If the admin is already in a team, nothing changes, and a
member who can't be added is skipped with a note. Joining a team shares nothing
private: memory and conversations stay each account's own.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

from opscompanion.auth import accounts, teams  # noqa: E402

DEMO = {"name": "Demo team", "admin": "alice",
        "members": ["alice=analyst,admin", "bob=approver", "carol=viewer"]}


def parse_member(text: str) -> tuple[str, list[str]]:
    user, _, roles = text.partition("=")
    if not user or not roles:
        raise argparse.ArgumentTypeError(f"expected user=role[,role], got {text!r}")
    return accounts.normalize_user_id(user), [r.strip() for r in roles.split(",") if r.strip()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", help="team name")
    ap.add_argument("--admin", help="the account that becomes the team's first admin")
    ap.add_argument("--member", action="append", type=parse_member, default=[],
                    help="user=role[,role]; roles: viewer, analyst, approver, admin")
    args = ap.parse_args(argv)
    if not args.name and not args.admin and not args.member:
        args.name, args.admin = DEMO["name"], DEMO["admin"]
        args.member = [parse_member(m) for m in DEMO["members"]]
    if not args.name or not args.admin:
        ap.error("--name and --admin go together")
    admin = accounts.normalize_user_id(args.admin)

    teams.ensure_schema()
    if teams.membership(admin) is not None:
        print(f"{admin} is already in a team; nothing changed.")
        return 0
    try:
        team_id = teams.bootstrap_team(args.name, admin)
    except ValueError:
        print(f"{admin} has no account, or it is disabled: run scripts/seed_users.py {admin} first.")
        return 1
    print(f"Team {args.name!r} created; {admin} is its admin.")

    for user, roles in args.member:
        try:
            if user == admin:
                teams.set_roles(admin, admin, sorted(set(roles) | {"admin"}))
            else:
                teams.add_member(admin, user, roles)
        except ValueError as e:
            print(f"  skipped {user}: {e}")
    for m in teams.members(team_id):
        print(f"  {m.user_id}: {', '.join(sorted(m.roles))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
