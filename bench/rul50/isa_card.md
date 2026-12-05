# Rul (`.rls`) v0.9 Compact ISA Reference Card

Output ONLY valid `.rls` text (no prose). Every `.rls` program is a flat, single-pass forward SSA graph: every node operand must reference a strictly earlier node (`$label`), or a function-relative node inside `Func`..`End`.

## 1. Header Directives (in order before `node`s)

- `cap <MASK>` — Required first directive. Names separated by `|`, or hex: `0x0` (`NONE`), `DIVERGE` (`0x08`), `FS_READ` (`0x10`), `FS_WRITE` (`0x20`), `NET` (`0x40`), `CLOCK` (`0x80`), `STDIO` (`0x100`), `TASK` (`0x200`), `FFI` (`0x400`). Example: `cap STDIO|FS_READ|DIVERGE`.
- `arena <id> len=<N> lane=f64x8 [mut] [align=64] [ver=1]` — Columnar `f64` input/mutable arena (`id` dense `0..A-1`).
- `data seg <id> "ascii"` or `data seg <id> hex "0011..."` — Read-only `const_data` segment (`id` dense `0..S-1`). **Proof numbering rule**: `data seg`, `br_table`, `call_table`, and `chan` automatically append a `ProofEntry` in file order. Always put explicit `proof 1..K` directives FIRST (before `data seg`/`br_table`/`call_table`/`chan`), OR number `proof <k>` sequentially after them!
- `br_table <id> default=<depth> targets=<d0>,<d1>,...` — Dense switch table (`id` dense `0..B-1`).
- `call_table <id> funcs=<f0>,<f1>,...` — Indirect call table (`id` dense `0..T-1`); all listed `func_id`s must share identical `FuncSig` and `FuncRegionEffect`.
- `chan <slot> cap=<C> kind=i64` or `chan <slot> cap=<C> kind=region:u8 max=<M>` — Bounded MPMC channel (`slot` in `0..63`, `C` in `1..=65536`).
- `ffi <id> lib="<soname>" sym="<c_name>" params=<p0,p1,...|none> ret=<i64|f64|void>` — C ABI import (`id` dense `0..F-1`, `0..=6` params; param kinds: `i64`, `f64`, `ptr_ro`, `ptr_nul`, `ptr_mut`). Requires `cap FFI`.
- `proof <1-based-id> rule=<kind> ...`:
  - `rule=slice_bounds target=<arena> lo=<lo> hi=<hi> witness=0`
  - `rule=loop_bound target=0 lo=0 hi=<max_iters> witness=0` (required on every `Loop` when `CAP_DIVERGE` is NOT set; `hi` in `1..=1000000`)
  - `rule=region_decl target=<slot> lo=<min_len> hi=<max_len> witness=<u8|i64|f64|mask>:<plain|input|output>`
  - `rule=region_index_in_bounds target=<slot> lo=0 hi=<hi> witness=0` (`hi <= min_len`)
  - `rule=func_sig target=<func_id> lo=<arity> hi=<elem0,elem1,...|0> witness=<i64|f64|u8|mask|void>` (`arity` in `0..=4`)
  - `rule=func_region_effect func=<fid> slot=<slot|none> pre=<owned|leased|moved> post=<owned|leased|moved>`
- `output $<label>` — Final directive. Must point to a non-void scalar node (or the entry `Func` node in a multi-function program).

## 2. Node Syntax & Type Lanes

`node $<name> = <Opcode> <lane> [fg=0] [pol=l1] [proof=0] [tok=pure] <operands>`
- Lanes: `f64x1`, `f64x4`, `f64x8`, `i64x1`, `u8x1`, `maskx1`, `maskx4`, `maskx8`.
- Columnar tokens: `tok=pure`, `tok=read(arena,ver)`, `tok=consume(arena,ver)`.
- Constants: `ConstF64 f64x1 const=<float>`, `ConstI64 i64x1 const_i64=<int>`.

## 3. Opcodes Quick Reference

### Columnar SIMD (`v0.4`, `cap 0x0`)
- `ArenaInput f64x8 fg=1 pol=simd tok=read(0,1) a=0 b=0`
- `ArenaSlice f64x8 fg=1 pol=simd proof=<k> a=$col b=0` (with `slice_bounds` proof `k`)
- Binary elementwise (`f64x8`/`f64x4`): `Add`, `Sub`, `Mul`, `Div`, `Min`, `Max` (`a=$x b=$y`; scalar `f64x1` broadcasts with `f64x8`)
- Unary elementwise (`f64x8`/`f64x1`): `Abs`, `Sqrt`, `Floor`, `Ceil`, `Ln`, `Exp` (`a=$x b=0`)
- FMA (`f64x8`/`f64x1`): `Fma f64x8 fg=1 pol=simd a=$a b=$b c=$c` (computes `a * b + c`)
- Comparisons (`maskx8`/`maskx1`): `CmpGt`, `CmpLt`, `CmpEq` (`a=$x b=$y`); mask ops: `MaskAnd`, `MaskOr` (`a=$m1 b=$m2`)
- Selection: `SelectZero f64x8 fg=1 pol=simd a=$mask b=$vals` (`mask ? vals : 0.0`)
- Reductions (`f64x1`): `ReduceSum`, `ReduceMax`, `ReduceMin` (`a=$col b=0`)
- Contract: `AssertContract f64x1 a=$scalar b=0`

### Structured Core (`v0.5`)
- Locals (`0..63`, must be initialized via `LocalSet` before `LocalGet`; inside `Func`, params are pre-initialized in locals `0..arity`):
  - `LocalSet <lane> a=<slot> b=$val`
  - `LocalGet <lane> a=<slot> b=0`
- Scalar arithmetic (`i64x1`/`u8x1`/`f64x1`): `Add`, `Sub`, `Mul`, `Div`, `Rem` (`i64x1`/`u8x1`), `BitAnd`, `BitOr`, `BitXor`, `Shl`, `ShrU`, `ShrS` (`i64x1`), `CmpGt`, `CmpLt`, `CmpLtU` (`i64x1`), `CmpEq`, `MaskNot` (`maskx1`, `a=$m b=0`), `Cast <dst_lane> a=$src b=0`.
- Control flow (SSA values defined inside a scope CANNOT be referenced outside it — pass state through `LocalSet`/`LocalGet`!):
  - `Block i64x1 a=0 b=0` ... `End i64x1 a=0 b=0` (branching to `Block` exits forward)
  - `Loop i64x1 proof=<loop_bound_or_0> a=0 b=0` ... `End i64x1 a=0 b=0` (branching to `Loop` jumps backward to header)
  - `If i64x1 a=$mask b=0` ... `[Else i64x1 a=0 b=0 ...]` `End i64x1 a=0 b=0`
  - `Br i64x1 a=<rel_depth> b=0`, `BrIf i64x1 a=$mask b=<rel_depth>` (`0` = innermost enclosing `Block`/`Loop`/`If`, `1` = next outer, etc.)
  - Standard loop idiom: `Block` -> `Loop` -> check exit `BrIf $done 1` -> body -> `Br 0` -> `End` -> `End`.
- Functions (`Func` scopes must cover the entire program if any `Func` is used; entry `Func` is named in `output $fn_main`):
  - `Func <ret_lane> a=<func_id> b=0` ... `Return <ret_lane> a=$val b=0` (or `a=0` for void) ... `End <ret_lane> a=$val b=1` (or `a=0 b=0` if all paths returned or void)
  - `Call <ret_lane> a=<func_id> b=<$arg0|none> c=<$arg1|none>` (for 3–4 args, place `CallArg i64x1 a=$arg2 b=<$arg3|none>` immediately before `Call`!)
- Regions (slots `0..63`, declared via `region_decl`):
  - `RegionNew <elem_lane> a=<slot> b=$len` (resets slot to `$len` zeroed elements; `Moved|Owned -> Owned`)
  - `RegionGrow <elem_lane> a=<slot> b=$delta` (appends `$delta` zeroed elements; returns new len `i64x1`)
  - `RegionLen i64x1 a=<slot> b=0`
  - `RegionLoad <elem_lane> [proof=<idx_proof>] a=<slot> b=$idx`
  - `RegionStore <elem_lane> [proof=<idx_proof>] a=<slot> b=$idx c=$val`
  - `RegionFree <elem_lane> a=<slot> b=0` (unmaps `min_len==0` region, sets len 0, stays `Owned`)
  - `u8:input` region is pre-populated with stdin bytes; `u8:output` region bytes are emitted as stdout!

### Ownership, ConstData & Dispatch (`v0.6`)
- `RegionLease <lane> a=<slot> b=0` (`Owned -> Leased`, read-only) / `RegionEndLease <lane> a=<slot> b=0` (`Leased -> Owned`)
- `RegionDrop <lane> a=<slot> b=0` (`Owned -> Moved`, requires `Plain`, `min_len == 0`)
- `RegionMove <lane> a=<src_slot> b=<dst_slot>` (`src: Owned->Moved, dst: Moved->Owned`, same elem, `Plain`, `dst.min_len==0`, `src.max_len<=dst.max_len`)
- `ConstDataLen i64x1 a=<seg_id> b=0`
- `ConstDataLoad <u8x1|i64x1> a=<seg_id> b=$byte_off`
- `BrTable i64x1 a=$sel_i64 b=<br_table_id>` (preceded by nested `Block`s; targets are relative depths)
- `CallIndirect <ret_lane> table=<table_id> idx=$idx_i64 b=<$arg0|none> c=<$arg1|none>` (preceded by `CallArg` if 3–4 args)

### OS Syscalls, Sockets, Epoll & Columnar Bridge (`v0.7`)
- `SysArgc i64x1 a=0 b=0` (`CAP_STDIO`, returns user arg count)
- `SysArgv i64x1 a=$arg_idx b=<dst_slot> c=$dst_off d=$max_len` (`CAP_STDIO`, returns copied len)
- `SysRead i64x1 a=$fd b=<dst_slot> c=$dst_off d=$len` (`fd 0` = `CAP_STDIO`, file = `CAP_FS_READ`, sock = `CAP_NET`)
- `SysWrite i64x1 a=$fd b=<src_slot> c=$src_off d=$len` (`fd 1/2` = `CAP_STDIO`, file = `CAP_FS_WRITE`, sock = `CAP_NET`)
- `SysClose i64x1 a=$fd b=0` (`CAP_FS_READ|CAP_FS_WRITE|CAP_NET`)
- `SysExit i64x1 a=$code b=0` (`CAP_STDIO`, exits immediately with `code` clamped `0..=63`)
- `SysOpenAt`: immediately preceded by `CallArg i64x1 a=$path_off b=$path_len c=$flags d=$mode`, then `SysOpenAt i64x1 a=$dirfd b=<path_slot>` (`dirfd=-100` is `AT_FDCWD`, `O_RDONLY=0`, `O_CREAT|O_WRONLY|O_TRUNC=577`, mode `420`=`0o644`).
- `SysStat`: immediately preceded by `CallArg i64x1 a=$path_off b=$path_len c=$flags` followed by `SysStat i64x1 a=$dirfd b=<path_slot|none> c=<out_i64_slot> d=$out_off` (writes 8 `i64`s starting at `out_off`: `[0]=size, [1]=mode, ...`)
- `SysClockGettime i64x1 a=$clock_id b=0` (`CAP_CLOCK`; `0=REALTIME`, `1=MONOTONIC`, returns ns)
- Sockets (`CAP_NET`):
  - `SysSocket i64x1 a=$domain b=$type c=$flags` (`AF_INET=2`, `SOCK_STREAM=1`, `SOCK_DGRAM=2`, `SOCK_NONBLOCK=2048`)
  - `SysSetsockopt i64x1 a=$fd b=$opt c=$val` (`1=SO_REUSEADDR`, `2=TCP_NODELAY`, `3=SO_REUSEPORT`)
  - `SysBind i64x1 a=$fd b=<addr_slot> c=$off d=$len` (`sockaddr_in` = 16B: `[2,0, port_hi,port_lo, 127,0,0,1, 0*8]`)
  - `SysListen i64x1 a=$fd b=$backlog`
  - `SysAccept i64x1 a=$fd b=<addr_slot|none> c=<$off|none> d=$flags`
  - `SysConnect i64x1 a=$fd b=<addr_slot> c=$off d=$len`
  - `SysGetsockname i64x1 a=$fd b=<addr_slot> c=$off d=$max_len`
  - `SysSendTo`: preceded by `CallArg i64x1 a=<addr_slot|none> b=<$addr_off|none> c=<$addr_len|none>`, then `SysSendTo i64x1 a=$fd b=<buf_slot> c=$buf_off d=$buf_len`
  - `SysRecvFrom`: preceded by `CallArg i64x1 a=<addr_slot|none> b=<$addr_off|none> c=<$addr_max|none>`, then `SysRecvFrom i64x1 a=$fd b=<buf_slot> c=$buf_off d=$buf_len`
  - `SysEpollCreate i64x1 a=$flags b=0`
  - `SysEpollCtl`: preceded by `CallArg i64x1 a=$events b=$token`, then `SysEpollCtl i64x1 a=$epfd b=$op c=$fd` (`op`: `1=ADD`, `2=DEL`, `3=MOD`; `events`: `1=EPOLLIN`, `4=EPOLLOUT`)
  - `SysEpollWait`: preceded by `CallArg i64x1 a=$max_ev b=$timeout_ms`, then `SysEpollWait i64x1 a=$epfd b=<out_i64_slot> c=$out_off` (writes `[events, token]` pairs)
- Columnar Region Bridge (`cap 0x0`, inside a pure Columnar Kernel `Func` with `fg=1 pol=simd`):
  - `RegionColumn f64x4 fg=1 pol=simd a=<f64_slot> b=<$len_i64|none>`
  - `RegionColumnStore f64x4 fg=1 pol=simd a=<f64_slot> b=<$len_i64|none> c=$vec`

### Channels, Tasks & `CAP_FFI` (`v0.8`–`v0.9`)
- Channels (`CAP_TASK`; blocking `ChanSend`/`ChanRecv` also need `CAP_DIVERGE`):
  - `ChanSend i64x1 a=<chan_slot> b=<$val_i64|src_region_slot>` (`0=ok`, `-32=EPIPE`; region `Owned -> Moved`)
  - `ChanTrySend i64x1 a=<chan_slot> b=<$val_i64|src_region_slot>` (`0=ok`, `-11=EAGAIN`, `-32=EPIPE`; region stays `Owned` on failure, `Owned -> Owned` statically — use `ChanSend` for `Owned -> Moved` region transfer)
  - `ChanRecv i64x1 a=<chan_slot> b=<0|dst_region_slot>` (`1=got`, `0=closed`; for scalar, follow with `ChanRecvVal i64x1 a=0 b=0`; for region, `dst_region_slot` must be `Moved` via `RegionDrop`, transitioning `Moved -> Owned`)
  - `ChanTryRecv i64x1 a=<chan_slot> b=<0|dst_region_slot>` (`1=got`, `0=closed`, `-11=EAGAIN`)
  - `ChanClose i64x1 a=<chan_slot> b=0`
- Tasks (`CAP_TASK|CAP_DIVERGE`):
  - Worker `Func` MUST have `func_region_effect` touching NO `Input`/`Output` regions, NO `pre=leased`, and NO `pre=owned` on `min_len > 0` regions (use `slot=none` if worker uses no regions!).
  - `TaskSpawn i64x1 a=<worker_fid> b=<$arg0|none> c=<$arg1|none>` (returns handle `i64`)
  - `TaskJoin i64x1 a=$handle b=0` (returns worker's `i64` result)
  - `TaskSelf i64x1 a=0 b=0`, `SysCpuCount i64x1 a=0 b=0`
- C ABI FFI (`CAP_FFI`):
  - `FfiBuf i64x1 a=<slot> b=<ptr_ro|ptr_nul|ptr_mut> c=$off_i64 d=$len_i64`
    - `ptr_ro` / `ptr_nul` REQUIRE `RegionLease` on `<slot>` (`U8`) BEFORE `FfiBuf` and `RegionEndLease` AFTER `FfiCall`!
    - `ptr_nul` REQUIRES `len >= 1`, `region[off + len - 1] == 0`, and no interior NULs!
    - `ptr_mut` REQUIRES `<slot>` (`U8` or `I64`, `Plain`/`Output`) to be `Owned` and NOT leased!
    - C `NULL` pointer sentinel (for `ptr_ro`/`ptr_mut`, NOT `ptr_nul`): `off = -1, len = 0`.
  - `FfiCall <i64x1|f64x1> a=<ffi_id> b=<$a0|none> c=<$a1|none> d=<$a2|none>` (for `void` return, use `i64x1` lane — returns `0`).
  - For 4–6 arguments, place `CallArg i64x1 proof=1 a=$a3 b=<$a4|none> c=<$a5|none>` IMMEDIATELY before `FfiCall`! (Note `proof=1` on `CallArg` is MANDATORY for `FfiCall`!)

## 4. Worked Examples (One Per Tier)

### Example A (Tier A — Columnar SIMD): Sum `x > 5.0`
```rls
cap 0x0
arena 0 len=8 lane=f64x8
node $x = ArenaInput f64x8 fg=1 pol=simd tok=read(0,1) a=0 b=0
node $c = ConstF64 f64x1 fg=1 pol=simd const=5.0
node $m = CmpGt maskx8 fg=1 pol=simd a=$x b=$c
node $s = SelectZero f64x8 fg=1 pol=simd a=$m b=$x
node $r = ReduceSum f64x1 fg=1 pol=simd a=$s b=0
node $o = AssertContract f64x1 fg=1 pol=simd a=$r b=0
output $o
```

### Example B (Tier B — Structured Core): Sum bytes in `u8:input`
```rls
cap 0x0
proof 1 rule=loop_bound target=0 lo=0 hi=1024 witness=0
proof 2 rule=region_decl target=0 lo=0 hi=1024 witness=u8:input
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $n = RegionLen i64x1 a=0 b=0
node $s0 = LocalSet i64x1 a=0 b=$z
node $s1 = LocalSet i64x1 a=1 b=$z
node $blk = Block i64x1 a=0 b=0
node $lp = Loop i64x1 proof=1 a=0 b=0
node $i = LocalGet i64x1 a=0 b=0
node $lt = CmpLt maskx1 a=$i b=$n
node $done = MaskNot maskx1 a=$lt b=0
node $exit = BrIf i64x1 a=$done b=1
node $b = RegionLoad u8x1 a=0 b=$i
node $bi = Cast i64x1 a=$b b=0
node $acc = LocalGet i64x1 a=1 b=0
node $acc2 = Add i64x1 a=$acc b=$bi
node $sa = LocalSet i64x1 a=1 b=$acc2
node $i2 = Add i64x1 a=$i b=$one
node $si = LocalSet i64x1 a=0 b=$i2
node $cont = Br i64x1 a=0 b=0
node $e1 = End i64x1 a=0 b=0
node $e2 = End i64x1 a=0 b=0
node $res = LocalGet i64x1 a=1 b=0
output $res
```

### Example C (Tier C — ConstData + `BrTable`)
```rls
cap 0x0
proof 1 rule=region_decl target=0 lo=0 hi=16 witness=u8:input
br_table 0 default=2 targets=0,1
node $i0 = ConstI64 i64x1 const_i64=0
node $sel_u8 = RegionLoad u8x1 a=0 b=$i0
node $sel = Cast i64x1 a=$sel_u8 b=0
node $s_out = LocalSet i64x1 a=0 b=$i0
node $b_out = Block i64x1 a=0 b=0
node $b_def = Block i64x1 a=0 b=0
node $b_1 = Block i64x1 a=0 b=0
node $b_0 = Block i64x1 a=0 b=0
node $bt = BrTable i64x1 a=$sel b=0
node $e0 = End i64x1 a=0 b=0
node $v0 = ConstI64 i64x1 const_i64=10
node $sv0 = LocalSet i64x1 a=0 b=$v0
node $br0 = Br i64x1 a=2 b=0
node $e1 = End i64x1 a=0 b=0
node $v1 = ConstI64 i64x1 const_i64=20
node $sv1 = LocalSet i64x1 a=0 b=$v1
node $br1 = Br i64x1 a=1 b=0
node $edef = End i64x1 a=0 b=0
node $vd = ConstI64 i64x1 const_i64=99
node $svd = LocalSet i64x1 a=0 b=$vd
node $eout = End i64x1 a=0 b=0
node $res = LocalGet i64x1 a=0 b=0
output $res
```

### Example D (Tier D — `CAP_STDIO` Syscalls)
```rls
cap STDIO
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=u8:plain
node $n64 = ConstI64 i64x1 const_i64=64
node $z = ConstI64 i64x1 const_i64=0
node $fd1 = ConstI64 i64x1 const_i64=1
node $rn = RegionNew u8x1 a=0 b=$n64
node $len = SysArgv i64x1 a=$z b=0 c=$z d=$n64
node $w = SysWrite i64x1 a=$fd1 b=0 c=$z d=$len
node $ex = SysExit i64x1 a=$z b=0
output $z
```

### Example E (Tier E — `CAP_FFI` `libcrypto.so.3` `SHA256` & 5-Arg `CallArg proof=1`)
```rls
cap FFI
ffi 0 lib="libcrypto.so.3" sym="SHA256" params=ptr_ro,i64,ptr_mut ret=void
proof 1 rule=region_decl target=0 lo=0 hi=1024 witness=u8:input
proof 2 rule=region_decl target=1 lo=32 hi=32 witness=u8:output
node $z = ConstI64 i64x1 const_i64=0
node $n32 = ConstI64 i64x1 const_i64=32
node $len = RegionLen i64x1 a=0 b=0
node $l0 = RegionLease u8x1 a=0 b=0
node $bin = FfiBuf i64x1 a=0 b=ptr_ro c=$z d=$len
node $bout = FfiBuf i64x1 a=1 b=ptr_mut c=$z d=$n32
node $rc = FfiCall i64x1 a=0 b=$bin c=$len d=$bout
node $u0 = RegionEndLease u8x1 a=0 b=0
output $rc
```
