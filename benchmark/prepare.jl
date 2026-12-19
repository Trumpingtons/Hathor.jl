# Builds the data folder of Hathor's benchmark once (data_folder() of sources.jl): every set fetched from where it is
# published, each file checked by its checksum, and pages.tsv, the index of the pages: their set, source, name, image
# and references, `**kern` (made from the MusicXML by Verovio where the source gives only MusicXML) and MusicXML. A file
# already there and right is not fetched again.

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
Each MusicXML reference of `pages` without its `**kern` converted by Verovio, a process for each, so that a file on which
Verovio fails or crashes leaves the others: as it is, and, when that fails, with its voices named again (humdrum.py,
`--voices`); the MusicXML files that do not convert either way.
"""
function convert_references!(pages::Vector{Page}, folder::AbstractString)
	todo = unique([(joinpath(folder, p.musicxml), joinpath(folder, p.kern)) for p in pages if !isfile(joinpath(folder, p.kern))])
	script = joinpath(@__DIR__, "humdrum.py")
	converted = asyncmap(todo; ntasks = Sys.CPU_THREADS) do (musicxml, kern)
		any(([], ["--voices"])) do voices
			success(pipeline(`$(verovio_python()) -I $(script) $(voices) $(musicxml) $(kern)`; stdout = devnull, stderr = devnull))
		end
	end
	String[musicxml for ((musicxml, _), ok) in zip(todo, converted) if !ok]
end

function prepare()
	folder = data_folder()
	mkpath(folder)
	pages = Page[]
	println("(b) homr-photo-pages: 40 photographs of 8 printed pages")
	prepare_photographs!(pages, folder)
	println("(c) JAZZMUS: 32 handwritten lead sheets")
	prepare_jazzmus!(pages, folder)
	println("(c) MusiCorpus: 315 handwritten pages of CVC.Dolores and UFAL.OmniOMR, read from its archive by ranges")
	prepare_musicorpus!(pages, folder)
	failed = convert_references!(pages, folder)
	open(joinpath(folder, "pages.tsv"), "w") do io
		println(io, join(fieldnames(Page), '\t'))
		for p in pages
			println(io, join((p.set, p.source, p.page, p.image, isfile(joinpath(folder, p.kern)) ? p.kern : "", p.musicxml, p.licence), '\t'))
		end
	end
	println(length(pages), " pages in ", joinpath(folder, "pages.tsv"), isempty(failed) ? "" :
		"; $(length(failed)) MusicXML references Verovio did not convert to **kern:\n  " * join(failed, "\n  "))
end

prepare()
