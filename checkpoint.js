// Read the data-only subset of ZIP-format torch.save. No Python, eval or code imports.
function readPth(buffer) {
  const fail =
    'Use a ZIP-format torch.save(model.state_dict(), "model.pth") checkpoint.';
  const bytes = new Uint8Array(buffer),
    d = new DataView(buffer),
    decoder = new TextDecoder();
  const u16 = (p) => d.getUint16(p, true),
    u32 = (p) => d.getUint32(p, true);
  const str = (p, len) => decoder.decode(bytes.subarray(p, p + len));
  let end = buffer.byteLength - 22;
  while (end >= 0 && end > buffer.byteLength - 65600 && u32(end) !== 0x06054b50)
    end--;
  check(end >= 0 && u32(end) === 0x06054b50, fail);
  const files = new Map();
  let start = u32(end + 16);
  for (let k = 0; k < u16(end + 10); k++) {
    check(
      u32(start) === 0x02014b50 && u16(start + 10) === 0,
      "Use the original uncompressed torch.save archive.",
    );
    const p = u32(start + 42),
      len = u32(start + 24),
      nm = u16(start + 28),
      key = str(start + 46, nm);
    const data = p + 30 + u16(p + 26) + u16(p + 28);
    check(u32(p) === 0x04034b50 && data + len <= end && !files.has(key), fail);
    files.set(key, bytes.subarray(data, data + len));
    start += 46 + nm + u16(start + 30) + u16(start + 32);
  }
  const meta = [...files.keys()].find((x) => x.endsWith("/data.pkl"));
  check(meta && !files.has(meta.replace("data.pkl", "constants.pkl")), fail);
  const prefix = meta.slice(0, -8),
    order = files.get(prefix + "byteorder");
  check(
    !order || decoder.decode(order) === "little",
    "Only little-endian weights are supported.",
  );
  const pickle = files.get(meta),
    view = new DataView(buffer, pickle.byteOffset, pickle.length);
  check(pickle.length <= 8 * 1024 * 1024, "Checkpoint metadata exceeds 8 MiB.");
  const stack = [],
    memo = new Map(),
    marks = [],
    symbol = Symbol(),
    storage = Symbol(),
    tensorTag = Symbol();
  let pos = 0,
    steps = 0,
    total = 0;
  function take(n) {
    const p = pos;
    pos += n;
    check(pos <= pickle.length, fail);
    return p;
  }
  const byte = () => pickle[take(1)],
    word = () => view.getUint32(take(4), true);
  const string = (n) => decoder.decode(pickle.subarray(take(n), pos));
  function line() {
    const e = pickle.indexOf(10, pos);
    check(e >= pos, fail);
    const v = string(e - pos);
    pos++;
    return v;
  }
  function group() {
    const i = marks.pop();
    check(i !== undefined && i <= stack.length, fail);
    return stack.splice(i);
  }
  function globalRef(name) {
    check(
      [
        "collections OrderedDict",
        "torch._utils _rebuild_tensor_v2",
        "torch._utils _rebuild_tensor",
        "torch._utils _rebuild_parameter",
        "torch FloatStorage",
        "torch HalfStorage",
        "torch DoubleStorage",
        "torch BFloat16Storage",
        "torch LongStorage",
        "torch IntStorage",
      ].includes(name),
      "Unsupported checkpoint object. Save just the state_dict, without the Python model or optimizer.",
    );
    return { [symbol]: name };
  }
  function rebuild(ref, args) {
    const name = ref?.[symbol];
    check(Array.isArray(args), fail);
    if (name === "collections OrderedDict") return new Map();
    if (name === "torch._utils _rebuild_parameter") {
      check(args[0]?.[tensorTag], fail);
      return args[0];
    }
    check(
      [
        "torch._utils _rebuild_tensor",
        "torch._utils _rebuild_tensor_v2",
      ].includes(name),
      fail,
    );
    const [store, offset, shape, stride] = args;
    check(
      store?.[storage] &&
        Number.isSafeInteger(offset) &&
        offset >= 0 &&
        Array.isArray(shape) &&
        Array.isArray(stride) &&
        shape.length === stride.length &&
        shape.length <= 6 &&
        shape.every(positive),
      fail,
    );
    const count = sizeOf(shape);
    let span = 1;
    for (let k = shape.length - 1; k >= 0; k--) {
      check(
        shape[k] === 1 || stride[k] === span,
        "Non-contiguous tensors must be saved with .contiguous().",
      );
      span *= shape[k];
    }
    const raw = store.raw,
      type = store.type,
      unit =
        type === "Float" || type === "Int"
          ? 4
          : type === "Double" || type === "Long"
            ? 8
            : 2;
    total += count;
    check(
      (offset + count) * unit <= raw.length && total <= 65000000,
      "Invalid or oversized tensor storage.",
    );
    const base = raw.byteOffset + offset * unit;
    let data;
    if (type === "Float" && base % 4 === 0)
      data = new Float32Array(buffer, base, count);
    else {
      data = new Float32Array(count);
      for (let j = 0; j < count; j++) {
        const pos = base + unit * j;
        if (type === "Float") data[j] = d.getFloat32(pos, true);
        else if (type === "Double") data[j] = d.getFloat64(pos, true);
        else if (type === "Long" || type === "Int")
          data[j] = d.getInt32(pos, true);
        else {
          const bits = u16(pos),
            bf = type === "BFloat16",
            n = bf ? 7 : 10,
            e = (bits & 32767) >> n;
          data[j] =
            (bits & 32768 ? -1 : 1) *
            2 ** (Math.max(e, 1) - (bf ? 127 : 15)) *
            ((e ? 1 : 0) + (bits & ((1 << n) - 1)) / 2 ** n);
          check(e !== (bf ? 255 : 31), "Non-finite model parameter.");
        }
      }
    }
    check(data.every(finite), "Non-finite model parameter.");
    return { [tensorTag]: true, shape, data };
  }
  function put(m, k, v) {
    check(
      m instanceof Map && (typeof k === "string" || Number.isSafeInteger(k)),
      fail,
    );
    m.set(k, v);
  }
  while (pos < pickle.length) {
    check(
      ++steps <= 600000 && stack.length < 100000 && marks.length < 1024,
      fail,
    );
    const op = byte();
    switch (op) {
      case 128:
        check(byte() <= 5, fail);
        break;
      case 149:
        take(8);
        break;
      case 40:
        marks.push(stack.length);
        break;
      case 41:
      case 93:
        stack.push([]);
        break;
      case 125:
        stack.push(new Map());
        break;
      case 78:
        stack.push(null);
        break;
      case 136:
      case 137:
        stack.push(op === 136);
        break;
      case 75:
        stack.push(byte());
        break;
      case 77:
        stack.push(view.getUint16(take(2), true));
        break;
      case 74:
        stack.push(view.getInt32(take(4), true));
        break;
      case 71:
        stack.push(view.getFloat64(take(8)));
        break;
      case 138: {
        const len = byte();
        check(len <= 7, fail);
        let x = 0;
        for (let j = 0; j < len; j++) x += byte() * 256 ** j;
        stack.push(x);
        break;
      }
      case 88:
        stack.push(string(word()));
        break;
      case 140:
      case 85:
        stack.push(string(byte()));
        break;
      case 99:
        stack.push(globalRef(line() + " " + line()));
        break;
      case 147: {
        let field = stack.pop(),
          module = stack.pop();
        check(typeof module === "string" && typeof field === "string", fail);
        stack.push(globalRef(module + " " + field));
        break;
      }
      case 113:
      case 114:
      case 148:
        memo.set(
          op === 113 ? byte() : op === 114 ? word() : memo.size,
          stack.at(-1),
        );
        break;
      case 104:
      case 106: {
        const n = op === 104 ? byte() : word();
        check(memo.has(n), fail);
        stack.push(memo.get(n));
        break;
      }
      case 133:
      case 134:
      case 135:
        stack.push(stack.splice(132 - op));
        break;
      case 116:
      case 108:
        stack.push(group());
        break;
      case 97: {
        const v = stack.pop();
        check(Array.isArray(stack.at(-1)), fail);
        stack.at(-1).push(v);
        break;
      }
      case 101: {
        const items = group();
        check(Array.isArray(stack.at(-1)), fail);
        for (const v of items) stack.at(-1).push(v);
        break;
      }
      case 115: {
        const v = stack.pop(),
          k = stack.pop();
        put(stack.at(-1), k, v);
        break;
      }
      case 117:
      case 100: {
        const items = group();
        if (op === 100) stack.push(new Map());
        for (let i = 0; i < items.length; i += 2)
          put(stack.at(-1), items[i], items[i + 1]);
        break;
      }
      case 98:
        check(stack.pop() instanceof Map && stack.at(-1) instanceof Map, fail);
        break;
      case 81: {
        const ref = stack.pop();
        check(
          Array.isArray(ref) &&
            ref[0] === "storage" &&
            typeof ref[2] === "string" &&
            /^\d+$/.test(ref[2]),
          fail,
        );
        const type = ref[1]?.[symbol]?.match(/^torch (\w+)Storage$/)?.[1],
          raw = files.get(prefix + "data/" + ref[2]);
        check(type && raw, fail);
        stack.push({ [storage]: true, type, raw });
        break;
      }
      case 82: {
        const args = stack.pop();
        stack.push(rebuild(stack.pop(), args));
        break;
      }
      case 46: {
        const obj = stack.pop();
        check(obj instanceof Map, fail);
        const root =
          obj.get("state_dict") ??
          obj.get("model_state_dict") ??
          obj.get("model") ??
          obj;
        // A manifest may describe a parameter-free LayerNorm or RMSNorm.
        check(root instanceof Map && (root.size || typeof obj.get("fmri_json") === "string"), fail);
        const weights = new Map();
        for (const [k, v] of root) {
          check(
            typeof k === "string" && k.length < 512 && v?.[tensorTag],
            fail,
          );
          const key = k.replace(/^(?:(?:module|_orig_mod)\.)+/, "");
          check(!weights.has(key), "Duplicate weight name: " + key);
          weights.set(key, v);
        }
        return {
          weights,
          manifest:
            typeof obj.get("fmri_json") === "string"
              ? JSON.parse(obj.get("fmri_json"))
              : null,
        };
      }
      default:
        throw new Error(fail + " Unsupported metadata operation " + op + ".");
    }
  }
  throw new Error(fail);
}
