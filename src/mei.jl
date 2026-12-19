# MEI files, of the Music Encoding Initiative: when each event of a score happens, and whether a file follows the MEI 5.1
# schema. As for MusicXML (music_xml_timeline.jl), the score stays the file it is: only the times, which a running sum
# over the file gives, are computed here, and everything else (pitches, accidentals, ties, lyrics) is read from the file
# by the event's number, with XPath (EzXML, or DuckDB's webbed extension).

"""
	MEI_EVENTS

The XPath of the events [`mei_timeline`](@ref) places in time, in the order it numbers them: every note, chord, rest
and space of the layers of the scores of the music of an MEI file (not those of the incipits of its header), and the rests, spaces and repeats that fill a whole bar (`mRest`,
`mSpace`, `multiRest`, `mRpt`, `mRpt2`). The notes of a chord come after it. Names are matched by `local-name()`, so that
the XPath finds them in MEI's namespace without declaring it, in EzXML as in DuckDB's webbed extension.
"""
const MEI_EVENTS = "//*[local-name()=\"music\"]//*[local-name()=\"score\"]//*[local-name()=\"layer\"]//*[" *
	join(("local-name()=\"$(name)\"" for name in ("note", "chord", "rest", "space", "mRest", "mSpace", "multiRest", "mRpt", "mRpt2")), " or ") * "]"

# The events that fill whole bars, and how many bars each fills (multiRest gives its own number in @num)
const MEI_WHOLE_BARS = Dict("mRest" => 1, "mSpace" => 1, "multiRest" => 1, "mRpt" => 1, "mRpt2" => 2)

# The durations of common music notation (MEI's data.DURATION.cmn), in crotchets
const MEI_DURATIONS = Dict("long" => 16 // 1, "breve" => 8 // 1, "maxima" => 32 // 1,
	(string(2^k) => 4 // 2^k for k in 0:11)...)

# The durations of mensural notation, whose lengths depend on the mensuration and are not placed in time here
const MEI_MENSURAL_DURATIONS = ("maxima", "longa", "brevis", "semibrevis", "minima", "semiminima", "fusa", "semifusa")

# Editorial alternatives: their children are readings of the same passage, each starting where the alternative starts
const MEI_ALTERNATIVES = ("app", "choice", "subst")

mei_attribute(node::EzXML.Node, name::AbstractString) = haskey(node, name) ? node[name] : nothing

"""The length of a bar of the metre `count`/`unit` (count may be a sum, as 3+2), in crotchets."""
mei_bar(count::AbstractString, unit::AbstractString) = sum(parse(Int, strip(c)) for c in split(count, '+')) * 4 // parse(Int, strip(unit))

"""The metre a `scoreDef`, `staffDef` or `meterSig` element sets, as the length of a bar, or `nothing`."""
function mei_metre(node::EzXML.Node)
	if EzXML.nodename(node) == "meterSig"
		count, unit = mei_attribute(node, "count"), mei_attribute(node, "unit")
	else
		count, unit = mei_attribute(node, "meter.count"), mei_attribute(node, "meter.unit")
		if count === nothing || unit === nothing
			for e in EzXML.eachelement(node)
				EzXML.nodename(e) == "meterSig" && return mei_metre(e)
			end
		end
	end
	count === nothing || unit === nothing ? nothing : mei_bar(count, unit)
end

"""The ratio a tuplet, or an event's own `@num` and `@numbase`, plays its notes at: numbase/num, numbase the power of two below num when it is not given."""
function mei_ratio(node::EzXML.Node)
	num = mei_attribute(node, "num")
	num === nothing && return 1 // 1
	n = parse(Int, num)
	base = mei_attribute(node, "numbase")
	(base === nothing ? prevpow(2, max(n - 1, 1)) : parse(Int, base)) // n
end

# What a walk over a score keeps: the time of each event; the metre of the score and of each stave, and their pulses to
# the crotchet (@ppq); the bars still to be given a length, those whose whole-bar events came before any metre; the
# elements of the file by their xml:id; and the ratio of the tuplets written apart from their notes (tupletSpan)
mutable struct MEIWalk
	path::String
	times::Dict{UInt, Tuple{Rational{Int}, Rational{Int}}}
	metre::Union{Nothing, Rational{Int}}
	staves::Dict{String, Rational{Int}}
	ppq::Union{Nothing, Int}
	stave_ppq::Dict{String, Int}
	unmeasured::Vector{Tuple{EzXML.Node, Int}}
	ids::Dict{String, EzXML.Node}
	spans::Dict{UInt, Rational{Int}}
end

# The XPaths here name elements by local-name(), so they are evaluated with no namespaces (EzXML would otherwise warn
# that MEI's namespace has no prefix)
const NO_NAMESPACES = Pair{String, String}[]

# A node of the document, as a key: the address of its node in libxml2
node_key(node::EzXML.Node) = UInt(node.ptr)

"""
The duration of the event `node` on the stave `staff`, in crotchets: its performed duration, `@dur.ppq` over the
stave's pulses to the crotchet, when the file gives both; otherwise its written duration (`@dur`, `@dots`) times
`ratio`, its own `@num` and `@numbase`, and the tuplet of a `tupletSpan` it is in. An event that copies another
(`@copyof`, `@sameas`) and has no duration of its own lasts as long as the other. 0 when it has no duration.
"""
function mei_duration(walk::MEIWalk, node::EzXML.Node, ratio::Rational{Int}, staff::AbstractString)
	source = node
	for link in ("copyof", "sameas")
		(haskey(source, "dur") || haskey(source, "dur.ppq") || !haskey(source, link)) && continue
		source = get(walk.ids, lstrip(first(split(source[link])), '#'), source)
	end
	ppq = get(walk.stave_ppq, staff, walk.ppq)
	ppq === nothing || !haskey(source, "dur.ppq") || return parse(Int, source["dur.ppq"]) // ppq
	dur = mei_attribute(source, "dur")
	dur === nothing && return 0 // 1
	dur in MEI_MENSURAL_DURATIONS && throw(ArgumentError("$(walk.path) is in mensural notation (a $(dur)): its durations depend on the mensuration, and are not placed in time."))
	base = get(MEI_DURATIONS, dur, nothing)
	base === nothing && throw(ArgumentError("$(walk.path) has a duration MEI does not have: dur=\"$(dur)\"."))
	dots = mei_attribute(source, "dots")
	d = dots === nothing ? 0 : parse(Int, dots)
	base * (2 - 1 // 2^d) * ratio * mei_ratio(source) * get(walk.spans, node_key(node), 1 // 1)
end

"""What a `scoreDef` or `staffDef` sets: the metre and pulses to the crotchet of the score, or of a stave by its `@n`, and of the staves it defines."""
function define!(walk::MEIWalk, node::EzXML.Node)
	metre = mei_metre(node)
	ppq = mei_attribute(node, "ppq")
	if EzXML.nodename(node) == "scoreDef"
		if metre !== nothing
			walk.metre = metre
			empty!(walk.staves)
		end
		ppq === nothing || (walk.ppq = parse(Int, ppq); empty!(walk.stave_ppq))
		for d in EzXML.findall(".//*[local-name()=\"staffDef\"]", node, NO_NAMESPACES)
			define!(walk, d)
		end
	elseif haskey(node, "n")
		metre === nothing || (walk.staves[node["n"]] = metre)
		ppq === nothing || (walk.stave_ppq[node["n"]] = parse(Int, ppq))
	end
	nothing
end

"""The ratio of each `tupletSpan` of the bar `measure` given to the events of its layer from its `@startid` to its `@endid`."""
function span_tuplets!(walk::MEIWalk, measure::EzXML.Node)
	for span in EzXML.findall(".//*[local-name()=\"tupletSpan\"]", measure, NO_NAMESPACES)
		(haskey(span, "startid") && haskey(span, "endid") && haskey(span, "num")) || continue
		start = get(walk.ids, lstrip(span["startid"], '#'), nothing)
		stop = get(walk.ids, lstrip(span["endid"], '#'), nothing)
		(start === nothing || stop === nothing) && continue
		layer = start
		while EzXML.hasparentelement(layer) && EzXML.nodename(layer) != "layer"
			layer = EzXML.parentelement(layer)
		end
		events = EzXML.findall(".//*[local-name()=\"note\" or local-name()=\"chord\" or local-name()=\"rest\" or local-name()=\"space\"]", layer, NO_NAMESPACES)
		keys = node_key.(events)
		first_at, last_at = findfirst(==(node_key(start)), keys), findfirst(==(node_key(stop)), keys)
		(first_at === nothing || last_at === nothing) && continue
		for k in first_at:last_at
			walk.spans[keys[k]] = get(walk.spans, keys[k], 1 // 1) * mei_ratio(span)
		end
	end
	nothing
end

mark!(walk::MEIWalk, node::EzXML.Node, at::Rational{Int}, length_of::Rational{Int}) = (walk.times[node_key(node)] = (at, length_of); nothing)

"""The events of a layer from `now`, in order; the time after them."""
function walk_layer!(walk::MEIWalk, node::EzXML.Node, now::Rational{Int}, staff::String, ratio::Rational{Int}, grace::Bool)
	for e in EzXML.eachelement(node)
		tag = EzXML.nodename(e)
		if tag in ("note", "rest", "space")
			d = grace || haskey(e, "grace") ? 0 // 1 : mei_duration(walk, e, ratio, staff)
			mark!(walk, e, now, d)
			now += d
		elseif tag == "chord"
			d = grace || haskey(e, "grace") ? 0 // 1 : mei_duration(walk, e, ratio, staff)
			mark!(walk, e, now, d)
			for n in EzXML.eachelement(e)
				EzXML.nodename(n) == "note" || continue
				mark!(walk, n, now, d == 0 || !haskey(n, "dur") ? d : mei_duration(walk, n, ratio, staff))
			end
			now += d
		elseif haskey(MEI_WHOLE_BARS, tag)
			bars = MEI_WHOLE_BARS[tag] * (tag == "multiRest" && haskey(e, "num") ? parse(Int, e["num"]) : 1)
			metre = get(walk.staves, staff, walk.metre)
			if metre === nothing
				mark!(walk, e, now, 0 // 1)
				push!(walk.unmeasured, (e, bars))
			else
				mark!(walk, e, now, bars * metre)
				now += bars * metre
			end
		elseif tag == "fTrem"
			# a fingered tremolo: its two notes or chords, each written with the length of the whole, alternate over it
			parts = [p for p in EzXML.eachelement(e) if EzXML.nodename(p) in ("note", "chord")]
			whole = isempty(parts) ? 0 // 1 : (grace ? 0 // 1 : mei_duration(walk, first(parts), ratio, staff))
			for (k, p) in enumerate(parts)
				at, d = now + (k - 1) * whole // length(parts), whole // length(parts)
				mark!(walk, p, at, d)
				for n in EzXML.eachelement(p)
					EzXML.nodename(n) == "note" && mark!(walk, n, at, d)
				end
			end
			now += whole
		elseif tag in MEI_ALTERNATIVES
			finish = now
			for reading in EzXML.eachelement(e)
				finish = max(finish, walk_layer!(walk, reading, now, staff, ratio, grace))
			end
			now = finish
		elseif tag == "meterSig"
			metre = mei_metre(e)
			metre === nothing || (walk.staves[staff] = metre)
		elseif tag == "tuplet"
			now = walk_layer!(walk, e, now, staff, ratio * mei_ratio(e), grace)
		else
			# beam, bTrem, graceGrp, supplied, unclear and the other containers: their events one after another
			now = walk_layer!(walk, e, now, staff, ratio, grace || tag == "graceGrp")
		end
	end
	now
end

"""The layers of a bar (or of a stave outside bars) from `start`; the time the bar ends."""
function walk_bar!(walk::MEIWalk, node::EzXML.Node, start::Rational{Int}, staff::String = "")
	finish = start
	for e in EzXML.eachelement(node)
		tag = EzXML.nodename(e)
		if tag == "layer"
			finish = max(finish, walk_layer!(walk, e, start, staff, 1 // 1, false))
		elseif tag == "staff"
			finish = max(finish, walk_bar!(walk, e, start, something(mei_attribute(e, "n"), "")))
		elseif tag == "staffDef"
			define!(walk, e)
		elseif tag != "scoreDef"
			finish = max(finish, walk_bar!(walk, e, start, staff))  # an ossia, or editorial markup around staves
		end
	end
	finish
end

"""The bars of a score, or of a section of it, from `start`, in order; the time after them."""
function walk_score!(walk::MEIWalk, node::EzXML.Node, start::Rational{Int})
	for e in EzXML.eachelement(node)
		tag = EzXML.nodename(e)
		if tag in ("scoreDef", "staffDef")
			define!(walk, e)
		elseif tag == "measure" || tag == "staff"
			empty!(walk.unmeasured)
			tag == "measure" && span_tuplets!(walk, e)
			finish = tag == "measure" ? walk_bar!(walk, e, start) : walk_bar!(walk, e, start, something(mei_attribute(e, "n"), ""))
			# whole-bar events that came before any metre last as long as the rest of the bar
			for (n, bars) in walk.unmeasured
				at, _ = walk.times[node_key(n)]
				mark!(walk, n, at, bars * (finish - start))
			end
			start = finish
		else
			start = walk_score!(walk, e, start)  # a section, an ending, editorial markup around bars
		end
	end
	start
end

"""The time of the event `e`: its own, or, for an event inside another (a reading of an alternative within a note), that of the event it is in."""
function mei_time(walk::MEIWalk, e::EzXML.Node, path::AbstractString)
	node = e
	while true
		time = get(walk.times, node_key(node), nothing)
		time === nothing || return time
		EzXML.hasparentelement(node) || error("$(path): an event of the file, a <$(EzXML.nodename(e))>, was not placed in time.")
		node = EzXML.parentelement(node)
	end
end

"""
	mei_timeline(path) -> NamedTuple of columns

When each event of the MEI file `path` (`.mei` or `.xml`, any version of MEI) happens, one row for each, in a Tables.jl
table:

- `element`: the event's number, counting the events as the XPath [`MEI_EVENTS`](@ref) finds them, in the order of the
  file, from 1: every note, chord, rest and space of the layers of its scores, and the rests and repeats of whole bars;
  the event's other content (`@pname`, `@oct`, `@accid`, `@tie`, its syllables) is read from the file by this number;
- `movement`: the number of its score (MEI's `<score>`), from 1, a score for each movement (`<mdiv>`);
- `measure`, `staff` and `layer`: the `@n` of its bar, stave and layer, as written, or `""`;
- `kind`: the event's name (`note`, `chord`, `rest`, `space`, `mRest`, ...);
- `onset`: when the event happens, from the start of its score, in crotchets, as an exact fraction;
- `duration`: how long it lasts, in crotchets: its performed duration, `@dur.ppq` over the `@ppq` of its stave or
  score, when the file gives them; otherwise its written duration (`@dur`, `@dots`), times the ratio of the tuplets it
  is in (`<tuplet>`, or `<tupletSpan>` from its `@startid` to its `@endid`), or that of its own `@num` and `@numbase`;
  an event that copies another (`@copyof`, `@sameas`) lasts as long as the other; 0 for a grace note.

The events are placed in time as MEI writes them: each layer of a bar starts where the bar starts, and each of its events
where the one before it ended; the notes of a chord start and last with it; the readings of an editorial alternative
(`app`, `choice`, `subst`) start together, and an event inside another event takes its time; the two notes of a fingered tremolo (`fTrem`) share its length. A rest of a
whole bar lasts as long as the bar of its metre (`@meter.count`, `@meter.unit` or `<meterSig>`, of the score or of its
stave), or, with no metre, as the bar's other layers. Each bar starts where the one before it ended, at the furthest
time any of its layers reached. The parts of an MEI file (`<parts>`) are not read, only its scores, and not the incipits of its header. Mensural notation,
whose durations depend on the mensuration, is not placed in time.
"""
mei_timeline(path::AbstractString) = mei_timeline(EzXML.readxml(path), path)

"""The timeline of an MEI `document` already read, `path` naming it in errors."""
function mei_timeline(document::EzXML.Document, path::AbstractString)
	root = EzXML.root(document)
	EzXML.namespace(root) == "http://www.music-encoding.org/ns/mei" ||
		throw(ArgumentError("$(path) is not an MEI file: its root <$(EzXML.nodename(root))> is not in MEI's namespace."))
	ids = Dict{String, EzXML.Node}()
	for e in EzXML.findall("//*[@xml:id]", root, NO_NAMESPACES)
		ids[e["xml:id"]] = e
	end
	walk = MEIWalk(path, Dict{UInt, Tuple{Rational{Int}, Rational{Int}}}(), nothing, Dict{String, Rational{Int}}(), nothing, Dict{String, Int}(),
		Tuple{EzXML.Node, Int}[], ids, Dict{UInt, Rational{Int}}())
	scores = EzXML.findall("//*[local-name()=\"music\"]//*[local-name()=\"score\"]", root, NO_NAMESPACES)
	movement_of = Dict{UInt, Int}()
	for (k, score) in enumerate(scores)
		walk.metre, walk.ppq = nothing, nothing
		empty!(walk.staves)
		empty!(walk.stave_ppq)
		walk_score!(walk, score, 0 // 1)
		movement_of[node_key(score)] = k
	end
	events = EzXML.findall(MEI_EVENTS, root, NO_NAMESPACES)
	movement, measure, staff, layer, kind = Int[], String[], String[], String[], String[]
	onset, duration = Rational{Int}[], Rational{Int}[]
	for e in events
		at, d = mei_time(walk, e, path)
		m = s = l = ""
		k = 0
		node = e
		while EzXML.hasparentelement(node)
			node = EzXML.parentelement(node)
			tag = EzXML.nodename(node)
			tag == "layer" && l == "" && (l = something(mei_attribute(node, "n"), ""))
			tag == "staff" && s == "" && (s = something(mei_attribute(node, "n"), ""))
			tag == "measure" && m == "" && (m = something(mei_attribute(node, "n"), ""))
			tag == "score" && (k = movement_of[node_key(node)]; break)
		end
		push!(movement, k); push!(measure, m); push!(staff, s); push!(layer, l); push!(kind, EzXML.nodename(e))
		push!(onset, at); push!(duration, d)
	end
	(; element = collect(1:length(events)), movement, measure, staff, layer, kind, onset, duration)
end

# The MEI 5.1 schema in RELAX NG, every module of MEI in one file, from the Music Encoding Initiative's repository of
# schemas at a fixed commit, checked by its SHA-256
const MEI_SCHEMA_ADDRESS = "https://raw.githubusercontent.com/music-encoding/schema/dfe16888cb4f395fb2064fec9d3ca509286ef8a7/5.1/mei-all.rng"
const MEI_SCHEMA_SHA256 = "24f0d6e53eebdaf6e85f91f38fccc479bf91a200e15177d5284070cafd3b29bc"

"""
	download_mei_schema(; folder = joinpath(models_folder(), "mei-5.1")) -> path

The MEI 5.1 schema in RELAX NG (`mei-all.rng`, with every module of MEI: common music notation, mensural notation,
neumes, tablature), downloaded the first time into `folder` from the Music Encoding Initiative's repository of schemas
(github.com/music-encoding/schema) and checked by its SHA-256. The path of `mei-all.rng`.
"""
function download_mei_schema(; folder::AbstractString = joinpath(models_folder(), "mei-5.1"))
	path = joinpath(mkpath(folder), "mei-all.rng")
	isfile(path) && return path
	bytes = take!(Downloads.download(MEI_SCHEMA_ADDRESS, IOBuffer(); headers = ["User-Agent" => "Hathor.jl (https://github.com/Trumpingtons/Hathor.jl)"]))
	bytes2hex(SHA.sha256(bytes)) == MEI_SCHEMA_SHA256 || error("mei-all.rng downloaded with a SHA-256 other than $(MEI_SCHEMA_SHA256).")
	write(path, bytes)
	path
end

# libxml2's xmlError (include/libxml/xmlerror.h), as its structured error handlers receive it
struct LibXMLError
	domain::Cint
	code::Cint
	message::Cstring
	level::Cint
	file::Cstring
	line::Cint
	str1::Cstring
	str2::Cstring
	str3::Cstring
	int1::Cint
	int2::Cint
	ctxt::Ptr{Cvoid}
	node::Ptr{Cvoid}
end

"""libxml2's structured error handler: the error added to the list of errors `errors` points to."""
function collect_mei_error(errors::Ptr{Cvoid}, e::Ptr{LibXMLError})
	list = unsafe_pointer_to_objref(errors)::Vector{XMLSchemaError}
	err = unsafe_load(e)
	push!(list, XMLSchemaError(err.line, err.message == C_NULL ? "" : strip(unsafe_string(err.message)), err.level == 1))
	nothing
end

"""
	validate_mei(path; schema = download_mei_schema()) -> Vector{Seshat.XMLSchemaError}

The places where the MEI file `path` breaks the MEI 5.1 schema, in RELAX NG, each with its line and libxml2's message,
in the order of their lines: none when the file is valid. A file that is not well-formed XML gives the parser's errors
instead. The schema is downloaded the first time ([`download_mei_schema`](@ref)); the Schematron rules it holds, which
check what a grammar cannot (that a reference points to an element of the file, say), are not checked. A file of an
earlier version of MEI (its `@meiversion`) may break the 5.1 schema where its own version allowed it.
"""
function validate_mei(path::AbstractString; schema::AbstractString = download_mei_schema())
	isfile(path) || throw(ArgumentError("there is no MEI file $(path)"))
	isfile(schema) || throw(ArgumentError("there is no schema $(schema)"))
	errors = XMLSchemaError[]
	handler = @cfunction(collect_mei_error, Cvoid, (Ptr{Cvoid}, Ptr{LibXMLError}))
	result = GC.@preserve errors begin
		context = pointer_from_objref(errors)
		parser = ccall((:xmlRelaxNGNewParserCtxt, XML2_jll.libxml2), Ptr{Cvoid}, (Cstring,), schema)
		parser == C_NULL && error("libxml2 cannot read the schema $(schema)")
		ccall((:xmlRelaxNGSetParserStructuredErrors, XML2_jll.libxml2), Cvoid, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}), parser, handler, context)
		grammar = ccall((:xmlRelaxNGParse, XML2_jll.libxml2), Ptr{Cvoid}, (Ptr{Cvoid},), parser)
		ccall((:xmlRelaxNGFreeParserCtxt, XML2_jll.libxml2), Cvoid, (Ptr{Cvoid},), parser)
		grammar == C_NULL && error("the schema $(schema) cannot be read: " * join((e.message for e in errors), "; "))
		empty!(errors)
		# the file read into a tree, its parser's errors (a file that is not well-formed) collected as the schema's are
		reader = ccall((:xmlNewParserCtxt, XML2_jll.libxml2), Ptr{Cvoid}, ())
		ccall((:xmlCtxtSetErrorHandler, XML2_jll.libxml2), Cvoid, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}), reader, handler, context)
		doc = ccall((:xmlCtxtReadFile, XML2_jll.libxml2), Ptr{Cvoid}, (Ptr{Cvoid}, Cstring, Ptr{Cchar}, Cint), reader, path, C_NULL, 2048)  # XML_PARSE_NONET
		ccall((:xmlFreeParserCtxt, XML2_jll.libxml2), Cvoid, (Ptr{Cvoid},), reader)
		r = Cint(-1)
		if doc != C_NULL
			validator = ccall((:xmlRelaxNGNewValidCtxt, XML2_jll.libxml2), Ptr{Cvoid}, (Ptr{Cvoid},), grammar)
			ccall((:xmlRelaxNGSetValidStructuredErrors, XML2_jll.libxml2), Cvoid, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}), validator, handler, context)
			r = ccall((:xmlRelaxNGValidateDoc, XML2_jll.libxml2), Cint, (Ptr{Cvoid}, Ptr{Cvoid}), validator, doc)
			ccall((:xmlRelaxNGFreeValidCtxt, XML2_jll.libxml2), Cvoid, (Ptr{Cvoid},), validator)
			ccall((:xmlFreeDoc, XML2_jll.libxml2), Cvoid, (Ptr{Cvoid},), doc)
		end
		ccall((:xmlRelaxNGFree, XML2_jll.libxml2), Cvoid, (Ptr{Cvoid},), grammar)
		r
	end
	result < 0 && isempty(errors) && error("libxml2 could not read or validate $(path) against $(schema)")
	sort!(errors; by = e -> e.line)
end
