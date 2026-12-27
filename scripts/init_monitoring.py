"""Prepare local Grafana paths and secrets on a new checkout. Never replace existing files."""
from pathlib import Path
import secrets
import os

def main():
    monitor=Path(__file__).resolve().parents[1]/'monitoring'
    state=monitor/'state'
    for folder in ('logs','plugins','grafana','prometheus'):
        (state/folder).mkdir(parents=True,exist_ok=True)
    for name in ('admin-password','secret-key'):
        path=state/name
        if not path.exists():
            with os.fdopen(os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),'w') as f:
                f.write(secrets.token_hex(32))
    for path in (monitor/'grafana.ini',monitor/'provisioning/dashboards/local.yml'):
        if not path.exists():
            path.parent.mkdir(parents=True,exist_ok=True)
            template=monitor/'templates'/(path.name+'.in')
            with path.open('x') as output:
                output.write(template.read_text().replace('@PROJECT_ROOT@',str(monitor.parent)))
if __name__=='__main__':
    main()
