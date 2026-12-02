"""Copy all local dataset versions and frozen splits; never sync or delete."""
import argparse
import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT=Path('/home/ubuntu/skripsi')
TARGET='gdrive:all about skripsi/data'
STATE=Path('/home/ubuntu/skripsi_drive_transfer_20261120')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true',help='Perform copy and then one-way checksum verification')
    args=parser.parse_args()
    os.umask(0o077)
    sources=sorted(p for p in ROOT.iterdir() if p.name=='dataset' or p.name.startswith('dataset_'))
    split=ROOT/'docs/project/assets/adult_split_20260929'
    if not sources or not split.is_dir():raise RuntimeError('Missing required data/split')
    sources.append(split)
    rows=[]
    for source in sources:
        for path in ([source] if source.is_file() else sorted(source.rglob('*'))):
            if path.is_symlink():raise RuntimeError('Inspect symlinks before copying')
            if path.is_file():
                st=path.stat()
                rows.append(dict(path=path.relative_to(ROOT).as_posix(),bytes=st.st_size,mtime_ns=st.st_mtime_ns))
    plan=dict(destination=TARGET,file_count=len(rows),total_bytes=sum(r['bytes'] for r in rows),
              sources=[p.relative_to(ROOT).as_posix() for p in sources],local_sources_deleted=False)
    print(json.dumps(plan,indent=2),flush=True)
    if not args.run:return
    if STATE.exists():raise RuntimeError('Existing transfer state; inspect before starting another transfer')
    STATE.mkdir(mode=0o700)
    (STATE/'source_manifest.json').write_text(json.dumps(rows,indent=2)+'\n')
    filters=[]
    for source in sources:
        rel=source.relative_to(ROOT).as_posix()
        filters.append('+ /'+rel+('/**' if source.is_dir() else ''))
    filters.append('- **')
    filter_path=STATE/'filters.txt';filter_path.write_text('\n'.join(filters)+'\n')
    def status(phase,**kwargs):
        value=dict(plan,phase=phase,updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**kwargs)
        tmp=STATE/'status.tmp';tmp.write_text(json.dumps(value,indent=2)+'\n');os.replace(tmp,STATE/'status.json')
        print(json.dumps({'phase':phase,**kwargs}),flush=True)
    common=['--retries','3','--low-level-retries','3','--contimeout','15s','--timeout','2m']
    binary=shutil.which('rclone')
    if not binary:raise RuntimeError('rclone missing')
    status('creating_destination')
    with (STATE/'driver.log').open('a') as stream:
        rc=subprocess.run([binary,'mkdir',TARGET,*common],stdout=stream,stderr=stream).returncode
        if rc:status('failed',step='mkdir',returncode=rc);return
        status('copying')
        rc=subprocess.run([binary,'copy',str(ROOT),TARGET,'--filter-from',str(filter_path),
            '--immutable','--transfers','4','--checkers','8','--drive-chunk-size','32M',
            '--tpslimit','8','--stats','30s','--stats-one-line','--log-level','INFO',
            '--log-file',str(STATE/'copy.log'),*common],stdout=stream,stderr=stream).returncode
        if rc:status('failed',step='copy',returncode=rc);return
        changed=[r['path'] for r in rows if not (ROOT/r['path']).is_file() or
                 ((ROOT/r['path']).stat().st_size,(ROOT/r['path']).stat().st_mtime_ns)!=(r['bytes'],r['mtime_ns'])]
        if changed:status('failed',step='source_changed',changed_paths=changed);return
        status('verifying')
        rc=subprocess.run([binary,'check',str(ROOT),TARGET,'--filter-from',str(filter_path),
            '--one-way','--checkers','8','--tpslimit','8','--stats','30s',
            '--log-file',str(STATE/'check.log'),'--combined',str(STATE/'check_results.txt'),*common],
            stdout=stream,stderr=stream).returncode
        status('verified' if rc==0 else 'failed',step='check',returncode=rc,
               verification='rclone one-way common-hash check (normally MD5 on Drive), not a full restore test')


if __name__=='__main__':main()
