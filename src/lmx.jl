# The Linearized MusicXML (LMX) of Zeus made into MusicXML, ported from its authors' code (github.com/ufal/olimpic-icdar24,
# at the commit f4f45ac: app/linearization/Delinearizer.py and vocabulary.py, app/symbolic/PitchAlternator.py,
# get_head_attributes.py, sort_attributes.py, fractional_durations_to_actual.py and part_to_score.py), Copyright the
# Institute of Formal and Applied Linguistics, Charles University, MIT License.

const LMX_KEYS = ["key:fifths:$(f)" for f in -7:7]
const LMX_BEATS = ["beats:$(b)" for b in 1:16]
const LMX_BEAT_TYPES = ["beat-type:2", "beat-type:4", "beat-type:8", "beat-type:16"]
const LMX_CLEFS = ["clef:$(s)$(l)" for s in ("G", "C", "F") for l in 1:5]
"""LMX's note types, from the shortest to the longest, each worth twice the one before."""
const LMX_NOTE_TYPES = ["1024th", "512th", "256th", "128th", "64th", "32nd", "16th", "eighth", "quarter", "half", "whole",
	"breve", "long", "maxima"]
"""The length of each note type in crotchets."""
const LMX_CROTCHETS = Dict(t => 4 // 1024 * 2^(i - 1) for (i, t) in enumerate(LMX_NOTE_TYPES))
const LMX_PITCHES = ["$(s)$(o)" for o in 0:9 for s in ("C", "D", "E", "F", "G", "A", "B")]
const LMX_VOICES = ["voice:$(v)" for v in 1:12]
const LMX_TIME_MODIFICATIONS = ["3in2", "6in4", "2in1", "2in3", "5in4", "7in8", "7in6", "9in8", "4in3", "7in4", "4in6", "13in8",
	"22in16", "10in4", "12in8", "9in4", "10in8", "18in4", "16in8", "15in8", "5in3", "11in8", "11in12", "5in2", "8in2", "4in2",
	"7in1", "35in16", "9in2"]
const LMX_ACCIDENTALS = ["sharp", "flat", "natural", "double-sharp", "flat-flat", "natural-sharp", "natural-flat"]
const LMX_STEMS = ["stem:up", "stem:down", "stem:none"]
const LMX_STAVES = ["staff:1", "staff:2", "staff:3"]
const LMX_BEAMS = ["beam:begin", "beam:end", "beam:forward-hook", "beam:backward-hook"]
const LMX_TREMOLO_MARKS = ["tremolo:$(m)" for m in 1:4]
const LMX_TREMOLO_TYPES = ["tremolo:single", "tremolo:start", "tremolo:stop", "tremolo:unmeasured"]
const LMX_EXTENDED = ["slur:start", "slur:stop", "fermata", "arpeggiate", "staccato", "accent", "strong-accent", "tenuto",
	"trill-mark", LMX_TREMOLO_TYPES..., LMX_TREMOLO_MARKS...]
const LMX_PREFIXES = Set(["print-object:no", "grace", "grace:slash", "chord", LMX_PITCHES..., "rest", "forward", "backup", LMX_VOICES...])
const LMX_NOTE_SUFFIXES = [LMX_TIME_MODIFICATIONS..., "dot", LMX_ACCIDENTALS..., LMX_STEMS..., LMX_STAVES..., LMX_BEAMS...,
	"tied:start", "tied:stop", "tuplet:start", "tuplet:stop", LMX_EXTENDED...]
const LMX_SUFFIXES = Set([LMX_NOTE_SUFFIXES..., LMX_BEATS..., LMX_BEAT_TYPES...])
const LMX_NOTE_ROOTS = Set([LMX_NOTE_TYPES..., "rest:measure"])
const LMX_ATTRIBUTE_ROOTS = Set(["time", LMX_KEYS..., LMX_CLEFS...])
const LMX_ROOTS = union(LMX_NOTE_ROOTS, LMX_ATTRIBUTE_ROOTS)
"""Every token of LMX."""
const LMX_TOKENS = Set(["measure", LMX_KEYS..., "time", LMX_BEATS..., LMX_BEAT_TYPES..., LMX_CLEFS..., LMX_PREFIXES...,
	LMX_NOTE_ROOTS..., LMX_NOTE_SUFFIXES...])

"""An item of a bar: its root token (a note type, a clef, a key or `time`), the tokens before it and those after it."""
mutable struct LMXItem
	root::String
	prefixes::Vector{String}
	suffixes::Vector{String}
end

"""The state of a conversion: of the part, the length of a bar and the slurs open; of the bar, the stem, stave, voice and beams."""
mutable struct LMXState
	bar_length::Union{Nothing, Rational{Int}}
	open_slurs::Int
	stem::Union{Nothing, String}
	staff::Union{Nothing, String}
	voice::Union{Nothing, String}
	open_beams::Int
	open_grace_beams::Int
end

"""The last of the prefixes of `item` among `tokens`, taken from it (the others among them dropped), or `nothing`."""
function lmx_prefix!(item::LMXItem, tokens)
	found = nothing
	for i in length(item.prefixes):-1:1
		if item.prefixes[i] in tokens
			found === nothing && (found = item.prefixes[i])
			deleteat!(item.prefixes, i)
		end
	end
	found
end

"""The first of the suffixes of `item` among `tokens`, taken from it (the others among them dropped), or `nothing`."""
function lmx_suffix!(item::LMXItem, tokens)
	i = findfirst(in(tokens), item.suffixes)
	i === nothing && return nothing
	found = item.suffixes[i]
	filter!(!in(tokens), item.suffixes)
	found
end

"""All the suffixes of `item` among `tokens`, in their order, taken from it."""
function lmx_suffixes!(item::LMXItem, tokens)
	found = filter(in(tokens), item.suffixes)
	filter!(!in(tokens), item.suffixes)
	found
end

"""The items of a bar's tokens: each root with the prefixes before it and the suffixes after it; tokens left over dropped."""
function lmx_items(tokens::AbstractVector{String})
	items = LMXItem[]
	prefixes, suffixes = String[], String[]
	current = nothing
	for token in tokens
		if token in LMX_PREFIXES
			push!(prefixes, token)
		elseif token in LMX_SUFFIXES
			push!(suffixes, token)
		elseif token in LMX_ROOTS
			current === nothing || push!(items, LMXItem(current[1], current[2], suffixes))
			current = (token, prefixes)
			prefixes, suffixes = String[], String[]
		end
	end
	current === nothing || push!(items, LMXItem(current[1], current[2], suffixes))
	items
end

"""An element `name` with the text `text`, added to `parent`."""
lmx_element!(parent::EzXML.Node, name::AbstractString, text::AbstractString) = EzXML.addelement!(parent, name, text)

"""The length in crotchets of a note of `type`, with its `dots` and its time modification `modification` (`3in2`)."""
function lmx_length(type::AbstractString, modification, dots::Int = 0)
	crotchets = LMX_CROTCHETS[type]
	dot = crotchets / 2
	for _ in 1:dots
		crotchets += dot
		dot /= 2
	end
	if modification !== nothing
		actual, normal = parse.(Int, split(modification, "in"))
		crotchets *= normal // actual
	end
	crotchets
end

"""A rational as the authors write it in their durations before the divisions are known: `3`, `1/2`."""
lmx_rational(r::Rational{Int}) = denominator(r) == 1 ? string(numerator(r)) : "$(numerator(r))/$(denominator(r))"

"""The rational of a duration's text."""
function lmx_parse_rational(text::AbstractString)
	parts = split(text, '/')
	length(parts) == 1 ? parse(Int, parts[1]) // 1 : parse(Int, parts[1]) // parse(Int, parts[2])
end

"""The child elements of `node` named `name`."""
lmx_children(node::EzXML.Node, name::AbstractString) = [c for c in EzXML.eachelement(node) if EzXML.nodename(c) == name]

"""The first child element of `node` named `name`, or `nothing`."""
function lmx_child(node::EzXML.Node, name::AbstractString)
	for c in EzXML.eachelement(node)
		EzXML.nodename(c) == name && return c
	end
	nothing
end

"""The beams of a note (`begin`, `continue`, `end`, hooks) from its beam tokens, as many open as `open`; the beams now open."""
function lmx_beams!(note::EzXML.Node, beams::Vector{String}, open::Int)
	delta = count(==("beam:begin"), beams) - count(==("beam:end"), beams)
	delta < -open && (open = -delta)
	emitted = 0
	beam!(number, text) = (b = lmx_element!(note, "beam", text); b["number"] = string(number))
	if delta >= 0
		for i in 1:open
			beam!(i, "continue")
		end
		for _ in 1:delta
			open += 1
			beam!(open, "begin")
		end
		emitted = open
	else
		emitted = open
		open += delta
		for i in 1:open
			beam!(i, "continue")
		end
		for i in 1:-delta
			beam!(open + i, "end")
		end
	end
	for (i, hook) in enumerate(filter(b -> occursin("hook", b), beams))
		beam!(emitted + i, replace(split(hook, ':')[2], '-' => ' '))
	end
	max(open, 0)
end

"""A `note`, `forward` or `backup` element of an item whose root is a note type, added to `measure`."""
function lmx_notelike!(measure::EzXML.Node, item::LMXItem, state::LMXState)
	backup, forward = lmx_prefix!(item, ("backup",)), lmx_prefix!(item, ("forward",))
	if backup !== nothing || forward !== nothing
		element = EzXML.addelement!(measure, backup !== nothing ? "backup" : "forward")
		# a backup or a forward ends the beams of the voice before it
		state.open_beams = state.open_grace_beams = 0
		item.root == "rest:measure" && return element
		modification = lmx_suffix!(item, LMX_TIME_MODIFICATIONS)
		lmx_element!(element, "duration", lmx_rational(lmx_length(item.root, modification)))
		return element
	end
	no_print = lmx_prefix!(item, ("print-object:no",))
	grace = lmx_prefix!(item, ("grace",))
	grace_slash = lmx_prefix!(item, ("grace:slash",))
	chord = lmx_prefix!(item, ("chord",))
	rest = lmx_prefix!(item, ("rest",))
	pitch = lmx_prefix!(item, LMX_PITCHES)
	voice = lmx_prefix!(item, LMX_VOICES)
	modification = lmx_suffix!(item, LMX_TIME_MODIFICATIONS)
	dots = lmx_suffixes!(item, ("dot",))
	accidental = lmx_suffix!(item, LMX_ACCIDENTALS)
	stem = lmx_suffix!(item, LMX_STEMS)
	staff = lmx_suffix!(item, LMX_STAVES)
	beams = lmx_suffixes!(item, LMX_BEAMS)
	tied_start, tied_stop = lmx_suffix!(item, ("tied:start",)), lmx_suffix!(item, ("tied:stop",))
	tuplet_start, tuplet_stop = lmx_suffix!(item, ("tuplet:start",)), lmx_suffix!(item, ("tuplet:stop",))
	slurs = lmx_suffixes!(item, ("slur:start", "slur:stop"))
	fermata, arpeggiate = lmx_suffix!(item, ("fermata",)), lmx_suffix!(item, ("arpeggiate",))
	staccato, accent = lmx_suffix!(item, ("staccato",)), lmx_suffix!(item, ("accent",))
	strong_accent, tenuto = lmx_suffix!(item, ("strong-accent",)), lmx_suffix!(item, ("tenuto",))
	tremolo_type, tremolo_marks = lmx_suffix!(item, LMX_TREMOLO_TYPES), lmx_suffix!(item, LMX_TREMOLO_MARKS)
	trill = lmx_suffix!(item, ("trill-mark",))

	type = item.root == "rest:measure" ? nothing : item.root
	articulations = any(!isnothing, (staccato, accent, strong_accent, tenuto))
	ornaments = any(!isnothing, (tremolo_type, trill))
	notations = articulations || ornaments || !isempty(slurs) ||
		any(!isnothing, (tied_start, tied_stop, tuplet_start, tuplet_stop, fermata, arpeggiate))

	note = EzXML.addelement!(measure, "note")
	no_print === nothing || (note["print-object"] = "no")
	if grace !== nothing
		g = EzXML.addelement!(note, "grace")
		grace_slash === nothing || (g["slash"] = "yes")
	end
	chord === nothing || EzXML.addelement!(note, "chord")
	if rest !== nothing
		r = EzXML.addelement!(note, "rest")
		type === nothing && (r["measure"] = "yes")
	elseif pitch !== nothing
		p = EzXML.addelement!(note, "pitch")
		lmx_element!(p, "step", pitch[1:1])
		lmx_element!(p, "octave", pitch[2:end])
	end
	if grace === nothing
		if type === nothing
			state.bar_length === nothing || lmx_element!(note, "duration", lmx_rational(state.bar_length))
		else
			lmx_element!(note, "duration", lmx_rational(lmx_length(type, modification, length(dots))))
		end
	end
	tied_stop === nothing || (EzXML.addelement!(note, "tie")["type"] = "stop")
	tied_start === nothing || (EzXML.addelement!(note, "tie")["type"] = "start")
	voice === nothing || (state.voice = split(voice, ':')[2])
	state.voice === nothing || lmx_element!(note, "voice", state.voice)
	type === nothing || lmx_element!(note, "type", type)
	for _ in dots
		EzXML.addelement!(note, "dot")
	end
	accidental === nothing || lmx_element!(note, "accidental", accidental)
	if modification !== nothing
		actual, normal = split(modification, "in")
		m = EzXML.addelement!(note, "time-modification")
		lmx_element!(m, "actual-notes", actual)
		lmx_element!(m, "normal-notes", normal)
	end
	if rest === nothing && type != "whole"
		stem === nothing || (state.stem = split(stem, ':')[2])
		state.stem === nothing || lmx_element!(note, "stem", state.stem)
	end
	staff === nothing || (state.staff = split(staff, ':')[2])
	state.staff === nothing || lmx_element!(note, "staff", state.staff)
	if chord === nothing && rest === nothing
		if grace !== nothing
			state.open_grace_beams = lmx_beams!(note, beams, state.open_grace_beams)
		else
			state.open_beams = lmx_beams!(note, beams, state.open_beams)
		end
	end
	notations || return note
	n = EzXML.addelement!(note, "notations")
	tied_stop === nothing || (EzXML.addelement!(n, "tied")["type"] = "stop")
	tied_start === nothing || (EzXML.addelement!(n, "tied")["type"] = "start")
	tuplet_stop === nothing || (EzXML.addelement!(n, "tuplet")["type"] = "stop")
	tuplet_start === nothing || (EzXML.addelement!(n, "tuplet")["type"] = "start")
	slur_elements = Tuple{String, Union{Nothing, String}}[]
	for slur in slurs
		if slur == "slur:stop"
			number = nothing
			if state.open_slurs > 0
				number = string(state.open_slurs)
				state.open_slurs -= 1
			end
			push!(slur_elements, ("stop", number))
		else
			state.open_slurs += 1
			push!(slur_elements, ("start", string(state.open_slurs)))
		end
	end
	# the stops first, then by number, as strings
	sort!(slur_elements; by = s -> (s[1] == "stop" ? 1 : 2, something(s[2], "1")))
	for (kind, number) in slur_elements
		s = EzXML.addelement!(n, "slur")
		s["type"] = kind
		number === nothing || (s["number"] = number)
	end
	fermata === nothing || EzXML.addelement!(n, "fermata")
	if articulations
		a = EzXML.addelement!(n, "articulations")
		for (token, name) in ((accent, "accent"), (strong_accent, "strong-accent"), (tenuto, "tenuto"), (staccato, "staccato"))
			token === nothing || EzXML.addelement!(a, name)
		end
	end
	if ornaments
		o = EzXML.addelement!(n, "ornaments")
		trill === nothing || EzXML.addelement!(o, "trill-mark")
		if tremolo_type !== nothing
			t = lmx_element!(o, "tremolo", tremolo_marks === nothing ? "3" : split(tremolo_marks, ':')[2])
			t["type"] = split(tremolo_type, ':')[2]
		end
	end
	arpeggiate === nothing || EzXML.addelement!(n, "arpeggiate")
	note
end

"""An attribute (key, time or clef) of an item, added to `attributes`."""
function lmx_attribute!(attributes::EzXML.Node, item::LMXItem, state::LMXState)
	if item.root in LMX_KEYS
		key = EzXML.addelement!(attributes, "key")
		lmx_element!(key, "fifths", split(item.root, ':')[end])
	elseif item.root == "time"
		beats, beat_type = lmx_suffix!(item, LMX_BEATS), lmx_suffix!(item, LMX_BEAT_TYPES)
		b = beats === nothing ? "4" : split(beats, ':')[end]
		t = beat_type === nothing ? "4" : split(beat_type, ':')[end]
		time = EzXML.addelement!(attributes, "time")
		lmx_element!(time, "beats", b)
		lmx_element!(time, "beat-type", t)
		state.bar_length = 4 // parse(Int, t) * parse(Int, b)
	else
		staff = lmx_suffix!(item, LMX_STAVES)
		sign_line = split(item.root, ':')[end]
		clef = EzXML.addelement!(attributes, "clef")
		lmx_element!(clef, "sign", sign_line[1:1])
		lmx_element!(clef, "line", sign_line[2:end])
		staff === nothing || (clef["number"] = split(staff, ':')[end])
	end
end

"""The tokens of a bar made into a `measure` element of `part`."""
function lmx_measure!(part::EzXML.Node, tokens::Vector{String}, state::LMXState, alternator)
	state.stem = state.staff = state.voice = nothing
	state.open_beams = state.open_grace_beams = 0
	measure = EzXML.addelement!(part, "measure")
	attributes = nothing
	previous = nothing
	for item in lmx_items(tokens)
		if item.root in LMX_ATTRIBUTE_ROOTS
			attributes === nothing && (attributes = EzXML.addelement!(measure, "attributes"))
			lmx_attribute!(attributes, item, state)
		else
			attributes = nothing
		end
		if item.root in LMX_NOTE_ROOTS
			# the next element is added at the end: a backup after a backup, or a forward after a forward, merged into it
			element = lmx_notelike!(measure, item, state)
			name = EzXML.nodename(element)
			if name in ("forward", "backup") && previous !== nothing && EzXML.nodename(previous) == name
				a, b = lmx_child(previous, "duration"), lmx_child(element, "duration")
				if a !== nothing && b !== nothing
					EzXML.setnodecontent!(a, lmx_rational(lmx_parse_rational(EzXML.nodecontent(a)) + lmx_parse_rational(EzXML.nodecontent(b))))
				end
				EzXML.unlink!(element)
			else
				previous = element
			end
		else
			previous = nothing
		end
	end
	lmx_alter!(alternator, measure)
	measure
end

"""The state of the alterations of the pitches: the key, and the notes whose ties start in this bar and in the one before."""
mutable struct LMXAlternator
	fifths::Int
	tie_starts::Dict{NTuple{3, String}, EzXML.Node}
	previous_tie_starts::Dict{NTuple{3, String}, EzXML.Node}
end

"""The stave, step and octave of a note as written, or `nothing` for a rest."""
function lmx_written_pitch(note::EzXML.Node)
	pitch = lmx_child(note, "pitch")
	pitch === nothing && return nothing
	staff = lmx_child(note, "staff")
	(staff === nothing ? "1" : EzXML.nodecontent(staff), EzXML.nodecontent(lmx_child(pitch, "step")),
		EzXML.nodecontent(lmx_child(pitch, "octave")))
end

"""How far `element` (a note not of a chord, a forward or a backup) moves the time, in crotchets."""
function lmx_advance(element::EzXML.Node)
	name = EzXML.nodename(element)
	name in ("note", "forward", "backup") || return 0 // 1
	duration = lmx_child(element, "duration")
	duration === nothing && return 0 // 1
	name == "note" && lmx_child(element, "chord") !== nothing && return 0 // 1
	d = lmx_parse_rational(EzXML.nodecontent(duration))
	name == "backup" ? -d : d
end

"""When a note starts, from the time `time` after the element before it: a chord's note starts with the note before it."""
function lmx_onset(note::EzXML.Node, time::Rational{Int})
	duration = lmx_child(note, "duration")
	d = duration === nothing ? 0 // 1 : lmx_parse_rational(EzXML.nodecontent(duration))
	lmx_child(note, "chord") === nothing ? time : time - d
end

const LMX_ALTERATIONS = Dict("sharp" => 1, "flat" => -1, "natural" => 0, "double-sharp" => 2, "flat-flat" => -2,
	"natural-sharp" => 1, "natural-flat" => -1)

"""
The `alter` of every note of `measure`, as the authors' `PitchAlternator` infers it: the accidental written on the same
step, octave and stave earlier in the bar or at the same time, else the key's, else none; a note tied from another takes
that one's pitch.
"""
function lmx_alter!(state::LMXAlternator, measure::EzXML.Node)
	accidentals = Dict{NTuple{3, String}, Vector{Tuple{Rational{Int}, String}}}()
	time = 0 // 1
	for element in EzXML.eachelement(measure)
		if EzXML.nodename(element) == "note" && (pitch = lmx_written_pitch(element)) !== nothing &&
				(accidental = lmx_child(element, "accidental")) !== nothing
			push!(get!(accidentals, pitch, Tuple{Rational{Int}, String}[]), (lmx_onset(element, time), EzXML.nodecontent(accidental)))
		end
		time += lmx_advance(element)
	end
	foreach(sort!, values(accidentals))
	state.previous_tie_starts, state.tie_starts = state.tie_starts, Dict{NTuple{3, String}, EzXML.Node}()
	sharps, flats = ("F", "C", "G", "D", "A", "E", "B"), ("B", "E", "A", "D", "G", "C", "F")
	time = 0 // 1
	for element in EzXML.eachelement(measure)
		name = EzXML.nodename(element)
		if name == "note" && (pitch = lmx_written_pitch(element)) !== nothing
			onset = lmx_onset(element, time)
			carried = [a for (t, a) in get(accidentals, pitch, Tuple{Rational{Int}, String}[]) if t <= onset]
			accidental = !isempty(carried) ? last(carried) :
				state.fifths > 0 && pitch[2] in sharps[1:state.fifths] ? "sharp" :
				state.fifths < 0 && pitch[2] in flats[1:-state.fifths] ? "flat" : nothing
			alter = accidental === nothing ? 0 : get(LMX_ALTERATIONS, accidental, 0)
			p = lmx_child(element, "pitch")
			old = lmx_child(p, "alter")
			old === nothing || EzXML.unlink!(old)
			if alter != 0
				a = EzXML.ElementNode("alter")
				EzXML.setnodecontent!(a, string(alter))
				EzXML.linknext!(lmx_child(p, "step"), a)
			end
			ties = [t["type"] for t in lmx_children(element, "tie")]
			if "stop" in ties
				start = haskey(state.tie_starts, pitch) ? pop!(state.tie_starts, pitch) :
					haskey(state.previous_tie_starts, pitch) ? pop!(state.previous_tie_starts, pitch) : nothing
				if start !== nothing
					# the pitch of the note the tie starts from, its alter with it
					for c in collect(EzXML.eachelement(p))
						EzXML.unlink!(c)
					end
					for c in EzXML.eachelement(lmx_child(start, "pitch"))
						lmx_element!(p, EzXML.nodename(c), EzXML.nodecontent(c))
					end
				end
			end
			"start" in ties && (state.tie_starts[pitch] = element)
		elseif name == "attributes"
			fifths = lmx_child(element, "key")
			fifths === nothing || (state.fifths = parse(Int, EzXML.nodecontent(lmx_child(fifths, "fifths"))))
		end
		time += lmx_advance(element)
	end
end

"""
The rests of a whole bar that the authors' conversion leaves without a duration, in a system without a time signature,
given one (Hathor's step, not the authors'): the time the `backup` straight after the rest goes back, or else the
furthest time the other elements of their bar reach, or, in a bar with nothing else, the length of the bar before it;
left without one when none is known.
"""
function lmx_bar_rests!(measures::Vector{EzXML.Node})
	before = 0 // 1
	for measure in measures
		rests = [e for e in EzXML.eachelement(measure) if EzXML.nodename(e) == "note" && lmx_child(e, "duration") === nothing &&
			(r = lmx_child(e, "rest")) !== nothing && haskey(r, "measure")]
		time, furthest = 0 // 1, 0 // 1
		for element in EzXML.eachelement(measure)
			time += lmx_advance(element)
			furthest = max(furthest, time)
		end
		bar = furthest > 0 ? furthest : before
		for rest in rests
			# the backup straight after the rest goes back by its length
			next = EzXML.hasnextelement(rest) ? EzXML.nextelement(rest) : nothing
			back = next !== nothing && EzXML.nodename(next) == "backup" ? lmx_child(next, "duration") : nothing
			length = back !== nothing ? lmx_parse_rational(EzXML.nodecontent(back)) : bar
			length > 0 || continue
			d = EzXML.ElementNode("duration")
			EzXML.setnodecontent!(d, lmx_rational(length))
			# after the rest element, where MusicXML puts the duration
			EzXML.linknext!(lmx_child(rest, "rest"), d)
			bar = max(bar, length)
		end
		bar > 0 && (before = bar)
	end
end

"""The order of the elements of `attributes` in MusicXML 4.0."""
const LMX_ATTRIBUTE_ORDER = ["footnote", "level", "divisions", "key", "time", "staves", "part-symbol", "instruments", "clef",
	"staff-details", "transpose", "for-part", "directive", "measure-style"]

"""The first bar's `attributes` before its notes, made if it has none, its children put in MusicXML's order with `extra`."""
function lmx_head_attributes!(measure::EzXML.Node, extra::EzXML.Node)
	first_child = nothing
	for c in EzXML.eachelement(measure)
		first_child = c
		break
	end
	attributes = first_child !== nothing && EzXML.nodename(first_child) == "attributes" ? first_child : nothing
	if attributes === nothing
		attributes = EzXML.ElementNode("attributes")
		first_child === nothing ? EzXML.link!(measure, attributes) : EzXML.linkprev!(first_child, attributes)
	end
	children = [collect(EzXML.eachelement(attributes)); extra]
	foreach(EzXML.unlink!, children[1:end - 1])
	sort!(children; by = c -> (findfirst(==(EzXML.nodename(c)), LMX_ATTRIBUTE_ORDER), haskey(c, "number") ? c["number"] : "1"))
	foreach(c -> EzXML.link!(attributes, c), children)
end

"""
	lmx_music_xml(lmx) -> EzXML.Document

A system in Zeus's Linearized MusicXML (LMX), as [`read_system`](@ref) writes it, made into a MusicXML score of one part,
Piano, as the authors' `Delinearizer` makes it: tokens outside LMX and before the first `measure` dropped, each bar's
tokens grouped round their roots (note types, clefs, keys, times), the notes' stems, staves and voices carried from the
note before, beams numbered, slurs numbered as they open, alterations inferred from the key and the accidentals of
the bar, `staves` for a part of two staves or more, and `divisions`, the least that makes every duration whole. A rest
of a whole bar in a system without a time signature, which the authors leave without a duration, is given the length of
its bar (`lmx_bar_rests!`).
"""
function lmx_music_xml(lmx::AbstractString)
	document = EzXML.XMLDocument()
	score = EzXML.ElementNode("score-partwise")
	score["version"] = "3.1"
	EzXML.setroot!(document, score)
	list = EzXML.addelement!(score, "part-list")
	score_part = EzXML.addelement!(list, "score-part")
	score_part["id"] = "P1"
	lmx_element!(score_part, "part-name", "Piano")
	part = EzXML.addelement!(score, "part")
	part["id"] = "P1"
	tokens = filter(in(LMX_TOKENS), split(lmx))
	state = LMXState(nothing, 0, nothing, nothing, nothing, 0, 0)
	alternator = LMXAlternator(0, Dict{NTuple{3, String}, EzXML.Node}(), Dict{NTuple{3, String}, EzXML.Node}())
	bars = Vector{String}[]
	for token in tokens
		if token == "measure"
			push!(bars, String[])
		elseif !isempty(bars)
			push!(bars[end], token)
		end
	end
	for bar in bars
		lmx_measure!(part, bar, state, alternator)
	end
	measures = lmx_children(part, "measure")
	isempty(measures) && return document
	clefs = [c for m in measures for a in lmx_children(m, "attributes") for c in lmx_children(a, "clef")]
	staves = maximum((haskey(c, "number") ? parse(Int, c["number"]) : 1 for c in clefs); init = 1)
	if staves > 1
		s = EzXML.ElementNode("staves")
		EzXML.setnodecontent!(s, string(staves))
		lmx_head_attributes!(measures[1], s)
	end
	lmx_bar_rests!(measures)
	durations = [d for m in measures for e in EzXML.eachelement(m) for d in lmx_children(e, "duration")]
	divisions = foldl(lcm, (denominator(lmx_parse_rational(EzXML.nodecontent(d))) for d in durations); init = 1)
	d = EzXML.ElementNode("divisions")
	EzXML.setnodecontent!(d, string(divisions))
	lmx_head_attributes!(measures[1], d)
	for duration in durations
		EzXML.setnodecontent!(duration, string(numerator(lmx_parse_rational(EzXML.nodecontent(duration)) * divisions)))
	end
	document
end
