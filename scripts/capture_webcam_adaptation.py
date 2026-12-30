"""Collect unlabeled adaptation images; never loads a model or starts training."""
from argparse import ArgumentParser
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.webcam_collection import run

def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--check-camera",action="store_true",help="Read one real frame, report dimensions and release; save nothing")
    parser.add_argument("--session",help="Optional unique session ID; existing sessions cannot be overwritten")
    parser.add_argument("--notes",default="",help="Collection conditions; descriptive metadata, never automatic labels")
    args=parser.parse_args()
    try:
        run(check_camera=args.check_camera,notes=args.notes,session_id=args.session)
    except (RuntimeError,ValueError,FileExistsError,OSError) as exc:
        print(f"Collection stopped: {exc}",file=sys.stderr)
        return 1
    return 0
if __name__=="__main__":
    raise SystemExit(main())
