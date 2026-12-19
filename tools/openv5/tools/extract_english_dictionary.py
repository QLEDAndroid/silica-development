#!/usr/bin/env python3
import argparse
import struct
from pathlib import Path


def sections(image):
    pe = struct.unpack_from("<I", image, 0x3C)[0]
    optional = pe + 24
    base = struct.unpack_from("<Q", image, optional + 24)[0]
    table = optional + struct.unpack_from("<H", image, pe + 20)[0]
    found = {}
    for i in range(struct.unpack_from("<H", image, pe + 6)[0]):
        header = table + 40 * i
        name = image[header:header + 8].rstrip(b"\0").decode()
        found[name] = struct.unpack_from("<IIII", image, header + 8)
    return base, found


def entries(path):
    image = Path(path).read_bytes()
    base, found = sections(image)
    rdata_size, rdata_address, _, rdata_offset = found[".rdata"]
    data_size, _, data_raw_size, data_offset = found[".data"]

    def text(pointer):
        relative = pointer - base - rdata_address
        if pointer < base + rdata_address or relative >= rdata_size:
            return None
        start = end = rdata_offset + relative
        while end + 1 < len(image) and (image[end] or image[end + 1]):
            end += 2
        return image[start:end].decode("utf-16-le")

    for offset in range(data_offset, data_offset + min(data_size, data_raw_size) - 15, 16):
        word, pronunciation = (text(p) for p in struct.unpack_from("<QQ", image, offset))
        if word and pronunciation:
            yield word, pronunciation


def main():
    parser = argparse.ArgumentParser(description="Write the English dictionary inside VOCALOID's G2PAManager_ENG.dll as english-dictionary.tsv: "
                                                 "one hyphenated word and its pronunciation per line, in the dll's order.")
    parser.add_argument("dll", help="G2PAManager_ENG.dll from the VOCALOID6 or VOCALOID7 editor")
    parser.add_argument("output", help="the english-dictionary.tsv to write")
    arguments = parser.parse_args()
    with open(arguments.output, "w", encoding="utf-8", newline="\n") as output:
        for word, pronunciation in entries(arguments.dll):
            output.write(f"{word}\t{pronunciation}\n")


if __name__ == "__main__":
    main()
