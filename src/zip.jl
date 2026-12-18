# A reader of ZIP archives: the files of an archive, stored or compressed with Deflate, by name. Enough for the archives
# models are published in, one file or a few each.

"""
	zip_files(bytes, source) -> Dict{String, Vector{UInt8}}

The files of the ZIP archive `bytes`, by name, read from its central directory: each stored (method 0) or compressed with
Deflate (method 8), and checked by its CRC-32. `source` names the archive in errors.
"""
function zip_files(bytes::Vector{UInt8}, source::AbstractString)
	u16(i) = Int(ltoh(reinterpret(UInt16, view(bytes, i:i + 1))[1]))
	u32(i) = Int(ltoh(reinterpret(UInt32, view(bytes, i:i + 3))[1]))
	u64(i) = Int(ltoh(reinterpret(UInt64, view(bytes, i:i + 7))[1]))
	start = max(1, length(bytes) - 65557)
	last = findlast(i -> u32(i) == 0x06054b50, start:length(bytes) - 21)
	last === nothing && error("$(source) is not a ZIP archive: it has no end of central directory.")
	eocd = start + last - 1
	count, directory = u16(eocd + 10), u32(eocd + 16)
	if eocd > 20 && u32(eocd - 20) == 0x07064b50
		zip64 = u64(eocd - 20 + 8) + 1
		count, directory = u64(zip64 + 32), u64(zip64 + 48)
	end
	files = Dict{String, Vector{UInt8}}()
	i = directory + 1
	for _ in 1:count
		u32(i) == 0x02014b50 || error("$(source) has a broken central directory.")
		method, crc = u16(i + 10), UInt32(u32(i + 16))
		compressed, size = u32(i + 20), u32(i + 24)
		name_length, extra_length, comment_length = u16(i + 28), u16(i + 30), u16(i + 32)
		offset = u32(i + 42)
		name = String(bytes[i + 46:i + 45 + name_length])
		# ZIP64's sizes and offset, in its extra field (0x0001), in the order of the fields set to 0xffffffff
		j = i + 46 + name_length
		while j < i + 46 + name_length + extra_length
			id, n = u16(j), u16(j + 2)
			if id == 0x0001
				k = j + 4
				size == 0xffffffff && (size = u64(k); k += 8)
				compressed == 0xffffffff && (compressed = u64(k); k += 8)
				offset == 0xffffffff && (offset = u64(k))
			end
			j += 4 + n
		end
		local_header = offset + 1
		u32(local_header) == 0x04034b50 || error("$(source) has no local header for $(name).")
		first = local_header + 30 + u16(local_header + 26) + u16(local_header + 28)
		data = view(bytes, first:first + compressed - 1)
		content = method == 0 ? Vector{UInt8}(data) :
			method == 8 ? transcode(CodecZlib.DeflateDecompressor, Vector{UInt8}(data)) :
			error("$(name) of $(source) is compressed with the method $(method), which Hathor does not read.")
		length(content) == size || error("$(name) of $(source) has $(length(content)) bytes, not $(size).")
		zip_crc32(content) == crc || error("$(name) of $(source) fails its CRC-32.")
		endswith(name, '/') || (files[name] = content)
		i += 46 + name_length + extra_length + comment_length
	end
	files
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
