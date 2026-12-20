"""Verify the benchmark sources and record a new local build before reproducing."""
from pathlib import Path
import hashlib

HERE = Path(__file__).resolve().parent
RECORD = 'd55b4e2120527df0837956d176fcbf475c04902ae0acc76222cd0c57778348fc'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def manifest(root):
    original = (root / 'recorded.sha256').read_bytes()
    if digest(original) != RECORD:
        raise ValueError('recorded manifest changed')
    lines = []
    for line in original.decode().splitlines():
        expected, rel = line.split('  ', 1)
        path = (root.parent if rel.startswith('rapido/') else root) / rel
        actual = digest(path.read_bytes())
        if rel == 'mesh_render.dylib':
            print('Local renderer', actual, 'same binary' if actual == expected else 'different build')
        elif actual != expected:
            raise ValueError(f'file differs from recorded run: {rel}')
        lines.append(f'{actual}  {rel}\n')
    return ''.join(lines).encode()


def main():
    data = manifest(HERE)
    with (HERE / 'frozen.sha256').open('xb') as f:
        f.write(data)
    print('Local manifest', digest(data))


if __name__ == '__main__':
    main()
