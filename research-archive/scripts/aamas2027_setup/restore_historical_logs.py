"""Expand the losslessly bundled historical logs within this artifact only."""
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[2]


def main():
    archive = ROOT/'historical/historical_raw_logs.tar.xz'
    count = 0
    with tarfile.open(archive, 'r:xz') as tar:
        for item in tar:
            assert item.isfile() and item.name.startswith(('legacy/bridge/raw_logs/', 'historical/matched/raw_logs/'))
            destination = (ROOT/item.name).resolve()
            assert destination.is_relative_to(ROOT.resolve())
            data = tar.extractfile(item).read()
            if destination.exists():
                assert destination.read_bytes() == data, 'Existing historical log differs; not overwritten'
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(data)
            count += 1
    assert count == 2000
    print({'historical_files_restored': count, 'lossless': True})


if __name__ == '__main__':
    main()
