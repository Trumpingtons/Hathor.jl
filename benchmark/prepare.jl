# Builds the data folder of Hathor's benchmark once (data_folder() of sources.jl): every set fetched from where it is
# published, each file checked by its checksum, and pages.tsv, the index of the pages: their set, source, name, image
# and references, `**kern` (made from the MusicXML by Hathor where the source gives only MusicXML) and MusicXML; the
# pages of set (a) have their LilyPond source and MIDI file beside them, and no `**kern` yet, as Hathor does not read
# LilyPond. A file already there and right is not fetched again.

include("sources.jl")

using Tables

"""
The bytes at `address`, or those of `range` (counted from 1) when given, as the server sends them; asked again after
30 s, 1, 2, 4 and 8 minutes when the server answers that it has too many requests (429) or is unavailable (503).
"""
function fetch_bytes(address::AbstractString, range::Union{Nothing, UnitRange{Int}} = nothing)
	headers = ["User-Agent" => USER_AGENT]
	range === nothing || push!(headers, "Range" => "bytes=$(first(range) - 1)-$(last(range) - 1)")
	io = IOBuffer()
	for wait in (30, 60, 120, 240, 480, 0)
		try
			Downloads.download(address, io; headers)
			break
		catch e
			(e isa Downloads.RequestError && e.response.status in (429, 503) && wait > 0) || rethrow()
			truncate(io, 0)
			sleep(wait)
		end
	end
	bytes = take!(io)
	range === nothing || length(bytes) == length(range) || error("$(address) sent $(length(bytes)) bytes of the $(length(range)) asked for.")
	bytes
end

"""The file `path` from `address`, unless it is there with the SHA-256 `sha` (`nothing`: unless it is there)."""
function fetched!(path::AbstractString, address::AbstractString, sha)
	mkpath(dirname(path))
	isfile(path) && (sha === nothing || bytes2hex(open(SHA.sha256, path)) == sha) && return path
	write(path, fetch_bytes(address))
	sha === nothing || bytes2hex(open(SHA.sha256, path)) == sha || error("$(address) has a SHA-256 other than $(sha).")
	path
end

"""
A Python literal, as `repr` writes a dictionary of the datasets of Hugging Face: dictionaries, lists, tuples, texts in
single or double quotes with their escapes, integers, floats, `True`, `False` and `None`.
"""
function python_literal(text::AbstractString)
	s, i = String(text), Ref(1)
	skip() = (while i[] <= ncodeunits(s) && isspace(s[i[]]); i[] = nextind(s, i[]); end)
	function value()
		skip()
		c = s[i[]]
		if c in ('{', '[', '(')
			close = c == '{' ? '}' : c == '[' ? ']' : ')'
			i[] += 1
			items = Any[]
			pairs = Pair{Any, Any}[]
			while (skip(); s[i[]] != close)
				v = value()
				skip()
				if c == '{'
					s[i[]] == ':' || error("A dictionary without ':' at $(i[]).")
					i[] += 1
					push!(pairs, v => value())
				else
					push!(items, v)
				end
				skip()
				s[i[]] == ',' && (i[] += 1)
			end
			i[] += 1
			return c == '{' ? Dict{Any, Any}(pairs) : items
		elseif c in ('\'', '"')
			i[] += 1
			out = IOBuffer()
			while s[i[]] != c
				if s[i[]] == '\\'
					i[] = nextind(s, i[])
					e = s[i[]]
					if e == 'x' || e == 'u'
						n = e == 'x' ? 2 : 4
						print(out, Char(parse(UInt32, s[i[] + 1:i[] + n]; base = 16)))
						i[] += n
					else
						print(out, get(Dict('n' => '\n', 't' => '\t', 'r' => '\r', '\\' => '\\', '\'' => '\'', '"' => '"'), e, e))
					end
				else
					print(out, s[i[]])
				end
				i[] = nextind(s, i[])
			end
			i[] += 1
			return String(take!(out))
		end
		j = i[]
		while i[] <= ncodeunits(s) && !(s[i[]] in (',', ':', '}', ']', ')')) && !isspace(s[i[]])
			i[] = nextind(s, i[])
		end
		word = s[j:prevind(s, i[])]
		word == "True" && return true
		word == "False" && return false
		word == "None" && return nothing
		something(tryparse(Int, word), tryparse(Float64, word), word)
	end
	value()
end

"""A page of the index: its set, source, name, and the paths of its image and references, from the data folder."""
const Page = NamedTuple{(:set, :source, :page, :image, :kern, :musicxml, :licence), NTuple{7, String}}

# --- (a) clean pages engraved by computer ----------------------------------------------------------------------

"""The file `name` of a ZIP archive's bytes, by its name without folders."""
function zip_member(bytes::Vector{UInt8}, name::AbstractString, source::AbstractString)
	files = Hathor.zip_files(bytes, source)
	found = [k for k in keys(files) if basename(k) == name]
	length(found) == 1 || error("$(source) holds $(length(found)) files named $(name).")
	files[only(found)]
end

function prepare_engraved!(pages::Vector{Page}, folder::AbstractString)
	for piece in ENGRAVED.pieces
		base = joinpath("engraved", piece.name)
		address(file) = "$(ENGRAVED.site)/$(piece.folder)/$(file)"
		files = Dict{Symbol, String}()
		for kind in (:pdf, :source, :midi)
			(file, sha) = getfield(piece, kind)
			files[kind] = fetched!(joinpath(folder, base, file), address(file), sha)
		end
		pdf = files[:pdf]
		if endswith(pdf, ".zip")
			pdf = joinpath(folder, base, piece.page_pdf)
			isfile(pdf) || write(pdf, zip_member(read(files[:pdf]), piece.page_pdf, files[:pdf]))
		end
		if endswith(files[:source], ".zip")  # the source's files, in a folder of their own
			for (name, bytes) in Hathor.zip_files(read(files[:source]), files[:source])
				path = joinpath(folder, base, "source", name)
				mkpath(dirname(path))
				write(path, bytes)
			end
		end
		image = joinpath(base, "page.png")
		if !isfile(joinpath(folder, image))
			stem = joinpath(folder, base, "page")
			run(`$(Poppler_jll.pdftoppm()) -f $(piece.page) -l $(piece.page) -r 300 -gray -png -singlefile $(pdf) $(stem)`)
		end
		push!(pages, (set = "a", source = "Mutopia", page = piece.name, image, kern = "", musicxml = "", licence = piece.licence))
	end
end

# --- (b) photographs of printed scores ----------------------------------------------------------------------------

function prepare_photographs!(pages::Vector{Page}, folder::AbstractString)
	raw(path) = "https://raw.githubusercontent.com/$(PHOTOGRAPHS.repository)/$(PHOTOGRAPHS.commit)/$(path)"
	for (name, sha) in PHOTOGRAPHS.keys
		page = splitext(name)[1]
		fetched!(joinpath(folder, "photographs", page, "reference.musicxml"), raw("templates/keys/" * name), sha)
	end
	for (name, sha) in PHOTOGRAPHS.photos
		page = first(split(name, "__"))
		image = joinpath("photographs", page, name)
		fetched!(joinpath(folder, image), raw("photos/test/" * name), sha)
		push!(pages, (set = "b", source = "homr-photo-pages", page = splitext(name)[1], image,
			kern = joinpath("photographs", page, "reference.krn"), musicxml = joinpath("photographs", page, "reference.musicxml"),
			licence = PHOTOGRAPHS.licence))
	end
end

# --- (c) photographs of manuscripts: JAZZMUS ------------------------------------------------------------------------

function prepare_jazzmus!(pages::Vector{Page}, folder::AbstractString)
	parquet = fetched!(joinpath(folder, "sources", "jazzmus.parquet"),
		"https://huggingface.co/datasets/$(JAZZMUS.dataset)/resolve/$(JAZZMUS.commit)/$(JAZZMUS.file)", JAZZMUS.sha256)
	db = DuckDB.DB()
	wanted = Set(string.(JAZZMUS.pages))
	found = String[]
	for row in Tables.rows(DuckDB.execute(db, "SELECT id, annotation, image.bytes AS bytes FROM read_parquet(?)", [parquet]))
		id = string(row.id)
		id in wanted || continue
		encodings = python_literal(row.annotation)["encodings"]
		base = joinpath("manuscripts", "jazzmus", id)
		mkpath(joinpath(folder, base))
		write(joinpath(folder, base, "image.jpg"), row.bytes)
		write(joinpath(folder, base, "reference.krn"), encodings["**kern"])
		write(joinpath(folder, base, "reference.musicxml"), encodings["musicxml"])
		push!(found, id)
		push!(pages, (set = "c", source = "JAZZMUS", page = id, image = joinpath(base, "image.jpg"),
			kern = joinpath(base, "reference.krn"), musicxml = joinpath(base, "reference.musicxml"), licence = JAZZMUS.licence))
	end
	close(db)
	length(found) == length(wanted) || error("$(parquet) holds $(length(found)) of the $(length(wanted)) pages of JAZZMUS asked for.")
end

# --- (c) photographs of manuscripts: MusiCorpus ---------------------------------------------------------------------

"""
A file of the archive that `read_bytes` reads by ranges, in one request: its local header (30 bytes, its name, and an
extra field, here taken to be at most 1 KiB) with its data, read at once, and the rest asked for only when the extra
field is longer.
"""
function entry_content(read_bytes, entry::Hathor.ZipEntry)
	start = entry.offset + 1
	span = start:min(start + 30 + ncodeunits(entry.name) + 1024 + entry.compressed - 1, MUSICORPUS.size)
	bytes = read_bytes(span)
	read_part(range) = first(range) >= first(span) && last(range) <= last(span) ?
		bytes[range .- (first(span) - 1)] : read_bytes(range)
	Hathor.zip_content(read_part, entry, MUSICORPUS.address)
end

function prepare_musicorpus!(pages::Vector{Page}, folder::AbstractString)
	read_bytes(range) = isempty(range) ? UInt8[] : fetch_bytes(MUSICORPUS.address, range)
	entries = Dict(e.name => e for e in Hathor.zip_entries(read_bytes, MUSICORPUS.size, MUSICORPUS.address))
	content(name) = entry_content(read_bytes, entries[name])
	tests = Tuple{String, String}[]
	for (dataset, sha) in MUSICORPUS.datasets
		splits = content("$(MUSICORPUS.root)/$(dataset)/splits.json")
		bytes2hex(SHA.sha256(splits)) == sha || error("The splits of $(dataset) have a SHA-256 other than $(sha).")
		append!(tests, [(dataset, String(page)) for page in JSON.parse(String(splits))["test"]])
	end
	handwritten = asyncmap(tests; ntasks = 2) do (dataset, page)
		path = joinpath(folder, "manuscripts", "musicorpus", dataset, page, "metadata.json")
		if !isfile(path)
			mkpath(dirname(path))
			write(path, content("$(MUSICORPUS.root)/$(dataset)/$(page)/metadata.json"))
		end
		JSON.parse(read(path, String))["production"] == "handwritten"
	end
	wanted = tests[handwritten]
	length(wanted) == MUSICORPUS.pages || error("MusiCorpus has $(length(wanted)) handwritten test pages, not $(MUSICORPUS.pages).")
	asyncmap(wanted; ntasks = 2) do (dataset, page)
		base = joinpath("manuscripts", "musicorpus", dataset, page)
		for (file, name) in (("image.jpg", "image.jpg"), ("transcription.musicxml", "reference.musicxml"))
			path = joinpath(folder, base, name)
			entry = entries["$(MUSICORPUS.root)/$(dataset)/$(page)/$(file)"]
			isfile(path) && filesize(path) == entry.size && Hathor.zip_crc32(read(path)) == entry.crc && continue
			write(path, entry_content(read_bytes, entry))
		end
	end
	for (dataset, page) in wanted
		base = joinpath("manuscripts", "musicorpus", dataset, page)
		push!(pages, (set = "c", source = "MusiCorpus " * dataset, page, image = joinpath(base, "image.jpg"),
			kern = joinpath(base, "reference.krn"), musicxml = joinpath(base, "reference.musicxml"), licence = MUSICORPUS.licence))
	end
end

# --- the references in **kern ---------------------------------------------------------------------------------------

"""
The `**kern` of each MusicXML reference of `pages` whose source gives none (all but JAZZMUS, whose authors' own
`**kern` is what Jazzmus learnt to write), by Hathor's `music_xml_kern`, written each time anew.
"""
function convert_references!(pages::Vector{Page}, folder::AbstractString)
	for (musicxml, kern) in unique([(p.musicxml, p.kern) for p in pages if p.source != "JAZZMUS" && !isempty(p.musicxml)])
		write(joinpath(folder, kern), music_xml_kern(joinpath(folder, musicxml)))
	end
end

function prepare()
	folder = data_folder()
	mkpath(folder)
	pages = Page[]
	println("(a) Mutopia: a page of each of $(length(ENGRAVED.pieces)) famous pieces")
	prepare_engraved!(pages, folder)
	println("(b) homr-photo-pages: 40 photographs of 8 printed pages")
	prepare_photographs!(pages, folder)
	println("(c) JAZZMUS: 32 handwritten lead sheets")
	prepare_jazzmus!(pages, folder)
	println("(c) MusiCorpus: 315 handwritten pages of CVC.Dolores and UFAL.OmniOMR, read from its archive by ranges")
	prepare_musicorpus!(pages, folder)
	convert_references!(pages, folder)
	open(joinpath(folder, "pages.tsv"), "w") do io
		println(io, join(fieldnames(Page), '\t'))
		for p in pages
			println(io, join((p.set, p.source, p.page, p.image, p.kern, p.musicxml, p.licence), '\t'))
		end
	end
	println(length(pages), " pages in ", joinpath(folder, "pages.tsv"))
end

prepare()
