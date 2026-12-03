"""Delete old Databricks Apps deployment snapshots on app startup.

Every deploy copies the source code into /Users/<app-service-principal>/src/<deployment_id>.
Those folders belong to the app's service principal, so only the app itself can delete them.
Deployment IDs are time-ordered, so the highest ID is the newest deployment (the one
starting now). This script keeps that folder and removes every older one.
It never raises, so a cleanup problem can never stop the app from starting.
"""
import os


def main():
    client_id = os.getenv("DATABRICKS_CLIENT_ID")
    if not client_id:
        print("[cleanup] skipped: DATABRICKS_CLIENT_ID is not set", flush=True)
        return

    from databricks.sdk import WorkspaceClient

    base = f"/Users/{client_id}/src"
    w = WorkspaceClient()
    folders = sorted(
        (o.path for o in w.workspace.list(base)
         if o.path and getattr(o.object_type, "value", str(o.object_type)) == "DIRECTORY"),
        key=lambda p: p.rsplit("/", 1)[-1],
        reverse=True,
    )
    if len(folders) <= 1:
        print(f"[cleanup] nothing to delete ({len(folders)} snapshot)", flush=True)
        return

    keep = folders[0]
    print(f"[cleanup] keeping {keep.rsplit('/', 1)[-1]}", flush=True)
    removed = 0
    for path in folders[1:]:
        try:
            w.workspace.delete(path, recursive=True)
            removed += 1
        except Exception as err:
            print(f"[cleanup] could not delete {path}: {err}", flush=True)
    print(f"[cleanup] removed {removed} of {len(folders) - 1} old snapshot(s)", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        print(f"[cleanup] skipped: {err}", flush=True)
