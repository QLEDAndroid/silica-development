import struct, sys, math
from pathlib import Path
p = Path(sys.argv[1])
with open(p,'rb') as f:
    head = f.read(0x48)
    if head[:4] != b's5d ':
        print('bad magic'); raise SystemExit(1)
    version = struct.unpack_from('<I', head, 4)[0]
    num_entries = struct.unpack_from('<i', head, 0x20)[0]
    flags = list(head[0x24:0x28])
    hop, nh, nnb, neo, nwc, nyq, nfreqs = struct.unpack_from('<fiiiffi', head, 0x48-0x48+0x48) if False else struct.unpack('<fiiiffi', f.read(28))
    print(f'version={version} num_entries={num_entries} flags={flags} hop={hop} nh={nh} nnb={nnb} neo={neo} nfreqs={nfreqs}')
    f.seek(0x48+28+4*max(0,nfreqs-1)+4)
    if flags[0]==1:
        print('timbre model present; cannot cheaply skip -> falling back to header-only')
    offbase = f.tell()
    offs = struct.unpack('<%dI'%num_entries, f.read(4*num_entries))
    print('first offsets', offs[:5], 'last', offs[-3:])
    total_frames = 0
    counts = []
    for i,o in enumerate(offs):
        f.seek(offbase+o)
        n = struct.unpack('<i', f.read(4))[0]
        counts.append(n); total_frames += max(0,n)
    print('frames per entry:', counts)
    print('total frames', total_frames, 'sec@5ms', total_frames*0.005)
