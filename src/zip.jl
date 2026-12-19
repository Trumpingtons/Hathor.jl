# A reader of ZIP archives: the files of an archive, stored or compressed with Deflate, by name, read from its bytes in
# memory or from wherever a function gives them a range at a time, as a server answering requests for ranges.

"""An entry of the central directory of a ZIP archive: its name, compression method, CRC-32, compressed and full sizes, and where its local header starts (counted from 0)."""
struct ZipEntry
	name::String
	method::Int
	crc::UInt32
	compressed::Int
	size::Int
	offset::Int
end

# Little-endian integers of `bytes` from the place `i` (counted from 1)
zip_u16(bytes, i) = Int(ltoh(reinterpret(UInt16, view(bytes, i:i + 1))[1]))
zip_u32(bytes, i) = Int(ltoh(reinterpret(UInt32, view(bytes, i:i + 3))[1]))
zip_u64(bytes, i) = Int(ltoh(reinterpret(UInt64, view(bytes, i:i + 7))[1]))

"""
	zip_entries(read_bytes, total, source) -> Vector{ZipEntry}

The entries of the central directory of a ZIP archive of `total` bytes, with the sizes and offsets of ZIP64 where it
has them; `read_bytes(range)` gives the archive's bytes in `range` (counted from 1), so that an archive is read from
wherever its bytes are, in memory or a range at a time from a server. `source` names the archive in errors.
"""
function zip_entries(read_bytes, total::Integer, source::AbstractString)
	start = max(1, total - 65557)
	tail = read_bytes(start:total)
	last = findlast(i -> zip_u32(tail, i) == 0x06054b50, 1:length(tail) - 21)
	last === nothing && error("$(source) is not a ZIP archive: it has no end of central directory.")
	count, length_of, directory = zip_u16(tail, last + 10), zip_u32(tail, last + 12), zip_u32(tail, last + 16)
	if last > 20 && zip_u32(tail, last - 20) == 0x07064b50
		record = read_bytes(zip_u64(tail, last - 20 + 8) + 1:zip_u64(tail, last - 20 + 8) + 56)
		count, length_of, directory = zip_u64(record, 33), zip_u64(record, 41), zip_u64(record, 49)
	end
	bytes = read_bytes(directory + 1:directory + length_of)
	entries = ZipEntry[]
	i = 1
	for _ in 1:count
		zip_u32(bytes, i) == 0x02014b50 || error("$(source) has a broken central directory.")
		method, crc = zip_u16(bytes, i + 10), UInt32(zip_u32(bytes, i + 16))
		compressed, size = zip_u32(bytes, i + 20), zip_u32(bytes, i + 24)
		name_length, extra_length, comment_length = zip_u16(bytes, i + 28), zip_u16(bytes, i + 30), zip_u16(bytes, i + 32)
		offset = zip_u32(bytes, i + 42)
		name = String(bytes[i + 46:i + 45 + name_length])
		# ZIP64's sizes and offset, in its extra field (0x0001), in the order of the fields set to 0xffffffff
		j = i + 46 + name_length
		while j < i + 46 + name_length + extra_length
			id, n = zip_u16(bytes, j), zip_u16(bytes, j + 2)
			if id == 0x0001
				k = j + 4
				size == 0xffffffff && (size = zip_u64(bytes, k); k += 8)
				compressed == 0xffffffff && (compressed = zip_u64(bytes, k); k += 8)
				offset == 0xffffffff && (offset = zip_u64(bytes, k))
			end
			j += 4 + n
		end
		push!(entries, ZipEntry(name, method, crc, compressed, size, offset))
		i += 46 + name_length + extra_length + comment_length
	end
	entries
end

"""
	zip_content(read_bytes, entry, source) -> Vector{UInt8}

The file `entry` of a ZIP archive whose bytes `read_bytes(range)` gives ([`zip_entries`](@ref)): stored (method 0) or
compressed with Deflate (method 8), and checked by its size and CRC-32.
"""
function zip_content(read_bytes, entry::ZipEntry, source::AbstractString)
	header = read_bytes(entry.offset + 1:entry.offset + 30)
	zip_u32(header, 1) == 0x04034b50 || error("$(source) has no local header for $(entry.name).")
	first = entry.offset + 31 + zip_u16(header, 27) + zip_u16(header, 29)
	data = Vector{UInt8}(read_bytes(first:first + entry.compressed - 1))
	content = entry.method == 0 ? data :
		entry.method == 8 ? transcode(CodecZlib.DeflateDecompressor, data) :
		error("$(entry.name) of $(source) is compressed with the method $(entry.method), which Hathor does not read.")
	length(content) == entry.size || error("$(entry.name) of $(source) has $(length(content)) bytes, not $(entry.size).")
	zip_crc32(content) == entry.crc || error("$(entry.name) of $(source) fails its CRC-32.")
	content
end

"""
	zip_files(bytes, source) -> Dict{String, Vector{UInt8}}

The files of the ZIP archive `bytes`, by name, read from its central directory: each stored (method 0) or compressed with
Deflate (method 8), and checked by its CRC-32. `source` names the archive in errors.
"""
function zip_files(bytes::Vector{UInt8}, source::AbstractString)
	read_bytes(range) = view(bytes, range)
	Dict(e.name => zip_content(read_bytes, e, source) for e in zip_entries(read_bytes, length(bytes), source) if !endswith(e.name, '/'))
end

const ZIP_CRC_TABLE = let table = Vector{UInt32}(undef, 256)
	for n in 0:255
		c = UInt32(n)
		for _ in 1:8
			c = isodd(c) ? 0xedb88320 ⊻ (c >> 1) : c >> 1
		end
		table[n + 1] = c
	end
	table
end

"""The CRC-32 of `bytes`, as ZIP computes it."""
function zip_crc32(bytes::AbstractVector{UInt8})
	c = 0xffffffff
	@inbounds for b in bytes
		c = ZIP_CRC_TABLE[((c ⊻ b) & 0xff) + 1] ⊻ (c >> 8)
	end
	c ⊻ 0xffffffff
end
