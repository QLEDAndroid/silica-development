import sys, os, gc, json, math, struct, statistics
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import importlib.util
spec = importlib.util.spec_from_file_location('conv', 'r1_to_r2_std_converter.py')
m = importlib.util.module_from_spec(spec); sys.modules['conv']=m; spec.loader.exec_module(m)

path = sys.argv[1]
out_label = sys.argv[2] if len(sys.argv)>2 else Path(path).parent.name
r = m.NOFSReader(path)
raw = r.raw
print(f"FILE {path} size={len(raw)} entries={len(r.entries_list)}")

# entry inventory
inv = {}
for e in r.entries_list:
    dn = e.decoded_name
    top = dn.split('/')[0] if '/' in dn else dn
    top = top.replace('\x91','<x91>').replace('\x92','<x92>').replace('\x93','<x93>').replace('\x7f\x7f\x7f\x7f','<sig>')
    k = (e.entry_type, top)
    rec = inv.setdefault(k, {'n':0,'min':10**12,'max':0,'names':0})
    rec['n'] += 1
    if e.entry_type == m.NOFS_TYPE_TABLE_HEADER:
        sz = e.table_data_size
    else:
        sz = len(e.data)
    rec['min'] = min(rec['min'], sz); rec['max'] = max(rec['max'], sz)
print("INVENTORY:")
for (t,top),rec in sorted(inv.items()):
    print(f"  type=0x{t:04X} {top!r}: n={rec['n']} size={rec['min']}..{rec['max']}")

cfg = r.parse_feff_config(b'\x91')
print("X91:")
for tag in sorted(cfg):
    for k,v in cfg[tag].items():
        print(f"  t{tag} {k} = {v}")

def find(prefix):
    return [e for e in r.entries_list if e.decoded_name.startswith(prefix)]

txt_ents = [e for e in r.entries_list if e.decoded_name.endswith('.txt')]
txtp_ents = [e for e in r.entries_list if e.decoded_name.endswith('.txtp')]
thumb_ents = [e for e in r.entries_list if e.decoded_name.endswith('.thumb')]
lcod_ents = [e for e in r.entries_list if e.decoded_name.endswith('.lcod')]
print(f"txt={len(txt_ents)} txtp={len(txtp_ents)} thumb={len(thumb_ents)} lcod={len(lcod_ents)}")

HOP = 220.0/44100.0
res = {}
aggregate = {}
for g in sorted({e.decoded_name.split('/')[0] for e in lcod_ents}):
    print(f"GROUP {g!r}")
    def ukey(e):
        return e.decoded_name.rsplit('/',1)[-1].rsplit('.',1)[0]
    lc = {ukey(e): e for e in lcod_ents if e.decoded_name.startswith(g+'/')}
    th = {ukey(e): e for e in thumb_ents if e.decoded_name.startswith(g+'/')}
    tx = {ukey(e): e for e in txt_ents if e.decoded_name.startswith(g+'/')}
    tp = {ukey(e): e for e in txtp_ents if e.decoded_name.startswith(g+'/')}
    keys = sorted(set(lc)|set(th)|set(tx)|set(tp))
    print(f"  units lcod={len(lc)} thumb={len(th)} txt={len(tx)} txtp={len(tp)}")
    stats = dict(nunits=0, frames=0, mism_thumb=[], mism_txt=[], txt_endpoint=[],
                 flags={}, labels={}, voiced=0, unvoiced=0, f0min=None, f0max=None,
                 rdmin=9, rdmax=-9, specmin=None, specmax=None, bapmin=None, bapmax=None,
                 nan=0, inf=0, itemsizes=[], reps=[], thumbmin=None, thumbmax=None,
                 zero_ar2=0, txtp_diff=0, item0=None, txt0=None, txtp0=None)
    for k in keys:
        u = k
        lce = lc.get(k)
        the = th.get(k)
        if lce is None or the is None:
            continue
        stats['nunits'] += 1
        # txt
        te = tx.get(k)
        if te is not None:
            nn = len(lce.table_item_offsets)
            b = te.data
            magic, cnt = struct.unpack_from('<II', b, 0)
            pos = 8; eps=[]; fls=[]; labs=[]
            for _ in range(cnt):
                ep, fl, ll = struct.unpack_from('<dBH', b, pos); pos += 11
                lab = b[pos:pos+ll].decode('utf-8', 'replace'); pos += ll
                eps.append(ep); fls.append(fl); labs.append(lab)
                stats['flags'][fl] = stats['flags'].get(fl,0)+1
                stats['labels'][lab] = stats['labels'].get(lab,0)+1
            if cnt != nn: stats['mism_txt'].append([u,cnt,nn])
            if eps:
                stats['txt_endpoint'].append([round(eps[-1],6), round(nn*HOP,6)])
            stats['txt0'] = [cnt, round(eps[0],6) if eps else None, fls[:8], labs[:8]]
        # txtp compare
        tpe = tp.get(k)
        if tpe is not None and te is not None:
            if tpe.data != te.data: stats['txtp_diff'] += 1
            if stats['txtp0'] is None:
                b2=tpe.data; c2=struct.unpack_from('<I',b2,4)[0]; p2=8; eps2=[]; fl2=[]; lb2=[]
                for _ in range(c2):
                    ep,fl,ll=struct.unpack_from('<dBH',b2,p2); p2+=11
                    lb2.append(b2[p2:p2+ll].decode('utf-8','replace')); p2+=ll; eps2.append(ep); fl2.append(fl)
                stats['txtp0']=[c2, [round(x,6) for x in eps2[:8]], fl2[:8], lb2[:8]]
        # thumb
        b = r.get_table_item_payload(the.table_item_offsets[0])
        reps=[]; vals=[]
        for io in the.table_item_offsets:
            it = r.get_table_item_payload(io)
            fs = struct.unpack_from('<32f', it, 0); rep = struct.unpack_from('<h', it, 128)[0]
            vals.extend(fs); reps.append(rep)
        if any(x is None for x in ()) : pass
        stats['itemsizes'].append(len(b))
        stats['reps'].extend(reps)
        sv = [v for v in vals if math.isfinite(v)]
        if sv:
            stats['thumbmin'] = min(sv) if stats['thumbmin'] is None else min(stats['thumbmin'], min(sv))
            stats['thumbmax'] = max(sv) if stats['thumbmax'] is None else max(stats['thumbmax'], max(sv))
        if sum(reps) != nn:
            stats['mism_thumb'].append([u,sum(reps),nn])
        # lcod
        cnt = len(lce.table_item_offsets)
        stats['frames'] += cnt
        desc = lce
        # decode columns manually
        for io in lce.table_item_offsets:
            it = r.get_table_item_payload(io)
            c0 = it[0]/255.0
            f0 = struct.unpack_from('<f', it, 1)[0]
            rdq = struct.unpack_from('<H', it, 5)[0]
            rd = rdq/65535.0*5.0
            c3min, c3max = struct.unpack_from('<ff', it, 7)
            spec, off = m.decode_ar2_u16_vector(it, 15, 64, c3min, c3max)
            bmin, bmax = struct.unpack_from('<ff', it, off)
            bap = [bmin + it[off+8+i]/255.0*(bmax-bmin) for i in range(5)]
            if it[15:17] == b'\x00\x00': stats['zero_ar2'] += 1
            if c0 >= 0.5: stats['voiced'] += 1
            else: stats['unvoiced'] += 1
            if f0 > 0:
                stats['f0min'] = f0 if stats['f0min'] is None else min(stats['f0min'], f0)
                stats['f0max'] = f0 if stats['f0max'] is None else max(stats['f0max'], f0)
            stats['rdmin'] = min(stats['rdmin'], rd); stats['rdmax'] = max(stats['rdmax'], rd)
            for v in spec:
                if math.isnan(v): stats['nan'] += 1
                elif math.isinf(v): stats['inf'] += 1
            ssv = [v for v in spec if math.isfinite(v)]
            if ssv:
                stats['specmin'] = min(ssv) if stats['specmin'] is None else min(stats['specmin'], min(ssv))
                stats['specmax'] = max(ssv) if stats['specmax'] is None else max(stats['specmax'], max(ssv))
            stats['bapmin'] = min(bap) if stats['bapmin'] is None else min(stats['bapmin'], min(bap))
            stats['bapmax'] = max(bap) if stats['bapmax'] is None else max(stats['bapmax'], max(bap))
            if stats['item0'] is None: stats['item0'] = (len(it), c0, round(f0,3), round(rd,3), it[15:19].hex())
    # summarize
    if stats['txt_endpoint']:
        d = [abs(a-b) for a,b in stats['txt_endpoint']]
        stats['txt_endpoint_maxdiff'] = max(d)
        stats['txt_endpoint_bad'] = sum(1 for x in d if x > 0.006)
    else:
        stats['txt_endpoint_maxdiff']=None; stats['txt_endpoint_bad']=None
    stats['item_sizes'] = [min(stats['itemsizes']), int(statistics.median(stats['itemsizes'])), max(stats['itemsizes'])] if stats['itemsizes'] else None
    stats['rep_sum'] = sum(stats['reps']) if stats['reps'] else 0
    stats['rep_minmax'] = [min(stats['reps']), max(stats['reps'])] if stats['reps'] else None
    del stats['itemsizes']; del stats['reps']
    stats['mism_txt'] = stats['mism_txt'][:5]; stats['mism_thumb']=stats['mism_thumb'][:5]
    stats['labels'] = dict(sorted(stats['labels'].items(), key=lambda kv:-kv[1])[:25])
    print(json.dumps(stats, ensure_ascii=False, sort_keys=True))
    res[g] = stats
json.dump({'file': str(path), 'x91': cfg, 'groups': res}, open(f'_work/stats_{out_label}.json','w'), ensure_ascii=False, indent=1)
print("WROTE", f'_work/stats_{out_label}.json')
del r, raw
gc.collect()
