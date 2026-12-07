"""Lector de respaldo limitado al formato de los tres Parquet de GoEmotions."""
import struct

class Reader:
    def __init__(self, data, pos=0):
        self.data, self.pos = data, pos

    def byte(self):
        b = self.data[self.pos]
        self.pos += 1
        return b

    def uint(self):
        result = shift = 0
        while True:
            b = self.byte()
            result |= (b & 127) << shift
            if b < 128:
                return result
            shift += 7

    def take(self, n):
        block = self.data[self.pos:self.pos+n]
        if len(block) != n:
            raise ValueError('block too short')
        self.pos += n
        return block

    def value(self, kind):
        if kind in (1, 2):
            return kind == 1
        if kind == 3:
            return self.byte()
        if kind in (4, 5, 6):
            n = self.uint()
            return (n >> 1) ^ -(n & 1)
        if kind == 7:
            return struct.unpack('<d', self.take(8))[0]
        if kind == 8:
            return self.take(self.uint())
        if kind in (9, 10):
            header = self.byte()
            n, item_type = header >> 4, header & 15
            return [self.value(item_type) for _ in range(n if n != 15 else self.uint())]
        if kind == 12:
            return self.record()
        raise ValueError(kind)

    def record(self):
        fields = {}
        previous = 0
        while header := self.byte():
            delta, kind = header >> 4, header & 15
            previous = previous + delta if delta else self.value(4)
            fields[previous] = self.value(kind)
        return fields


def footer(data):
    size = struct.unpack('<I', data[-8:-4])[0]
    return Reader(data, len(data) - 8 - size).record()


def snappy(block):
    reader = Reader(block)
    expected = reader.uint()
    output = bytearray()
    while reader.pos < len(block):
        code = reader.byte()
        kind = code & 3
        if kind == 0:
            size = code >> 2
            if size >= 60:
                size = int.from_bytes(reader.take(size - 59), 'little')
            output.extend(reader.take(size + 1))
            continue
        if kind == 1:
            length = 4 + ((code >> 2) & 7)
            offset = ((code & 224) << 3) | reader.byte()
        else:
            length = 1 + (code >> 2)
            offset = int.from_bytes(reader.take(2 if kind == 2 else 4), 'little')
        if not 0 < offset <= len(output):
            raise ValueError('Referencia Snappy fuera del bloque.')
        segment = output[-offset:]
        output.extend((segment * ((length + offset - 1) // offset))[:length])
    if len(output) != expected:
        raise ValueError('Longitud Snappy incorrecta.')
    return output


def hybrid(payload, width, count):
    reader = Reader(payload)
    result = []
    mask = (1 << width) - 1
    while len(result) < count:
        header = reader.uint()
        if header < 2:
            raise ValueError('Bloque RLE vacío.')
        if header & 1:
            groups = header >> 1
            bits = int.from_bytes(reader.take(groups * width), 'little')
            n = min(count - len(result), groups * 8)
            result.extend((bits >> (i * width)) & mask for i in range(n))
        else:
            value = int.from_bytes(reader.take((width + 7) // 8), 'little')
            result.extend([value] * min(count - len(result), header >> 1))
    return result


def levels(reader, width, count):
    size = int.from_bytes(reader.take(4), 'little')
    return hybrid(reader.take(size), width, count)


def decode_column(data, meta):
    physical, _, path, codec, count = (meta[i] for i in range(1, 6))
    if codec != 1 or 11 not in meta or physical not in (2, 6):
        raise ValueError('Codificación Parquet fuera del formato previsto.')
    reader = Reader(data, meta[11])
    page = reader.record()
    if page[1] != 2 or page[7][2] != 2:
        raise ValueError('Se esperaba una página de diccionario PLAIN_DICTIONARY.')
    plain = Reader(snappy(reader.take(page[3])))
    dictionary = []
    for _ in range(page[7][1]):
        if physical == 2:
            dictionary.append(int.from_bytes(plain.take(8), 'little', signed=True))
        else:
            size = int.from_bytes(plain.take(4), 'little')
            dictionary.append(plain.take(size).decode('utf-8'))
    is_list = len(path) == 3
    result = []
    while count:
        page = reader.record()
        info = page[5]
        if page[1] != 0 or info[2] not in (2, 8) or info[3] != 3 or info[4] != 3:
            raise ValueError('Se esperaba una página de datos V1 con diccionario y niveles RLE.')
        n = info[1]
        if not 0 < n <= count:
            raise ValueError('Cantidad de valores de página inconsistente.')
        plain = Reader(snappy(reader.take(page[3])))
        repetitions = levels(plain, 1, n) if is_list else None
        full = 3 if is_list else 1
        definitions = levels(plain, 2 if is_list else 1, n)
        width = plain.byte()
        indices = iter(hybrid(plain.take(len(plain.data) - plain.pos), width, definitions.count(full)))
        for i, definition in enumerate(definitions):
            value = dictionary[next(indices)] if definition == full else None
            if is_list:
                if repetitions[i] == 0:
                    result.append(None if definition == 0 else [])
                if definition == full:
                    result[-1].append(value)
            else:
                result.append(value)
        count -= n
    return result


def read_goemotions(path):
    data = path.read_bytes()
    if data[:4] != b'PAR1' or data[-4:] != b'PAR1':
        raise ValueError('Archivo Parquet incompleto.')
    metadata = footer(data)
    rows = []
    for group in metadata[4]:
        columns = {col[3][3][0].decode(): decode_column(data, col[3]) for col in group[1]}
        if set(columns) != {'text', 'labels', 'id', 'text_es'}:
            raise ValueError('El esquema no coincide con GoEmotions en español.')
        if {len(column) for column in columns.values()} != {group[3]}:
            raise ValueError('El grupo de filas está incompleto.')
        rows.extend(dict(zip(columns, record)) for record in zip(*columns.values(), strict=True))
    if len(rows) != metadata[3]:
        raise ValueError('No coincide el total de filas de los metadatos.')
    return rows
