# A MusicXML score written as **kern, the encoding of notes of the Humdrum toolkit: a column (spine) for each stave,
# the lowest stave on the left, and in each spine a sub-spine for each voice of a bar; a line for each moment at which
# something starts. The times come from music_xml_timeline, the notes from the same elements of the file.

"""
The `**kern` duration (its "recip") of `duration` crotchets: the number of such notes in a semibreve (4, 8, 12 for a
quaver of a triplet), with up to `dots` dots, 0 for a breve and 00 for a long; any other duration as `q%p`, a duration
of p/q semibreves.
"""
function kern_recip(duration::Rational{Int}; dots::Integer = 2)
	duration > 0 || throw(ArgumentError("A duration of $(duration) crotchets has no **kern duration."))
	semibreves = duration // 4
	for d in 0:dots
		count = (2 - 1 // 2^d) / semibreves  # notes of the value without its dots in a semibreve
		denominator(count) == 1 && return string(numerator(count)) * "."^d
		numerator(count) == 1 && denominator(count) in (2, 4) && return (denominator(count) == 2 ? "0" : "00") * "."^d
	end
	string(denominator(semibreves), "%", numerator(semibreves))
end

"""The attribute `name` of `node`, or `default` when it has none."""
xml_attribute(node::EzXML.Node, name::AbstractString, default::AbstractString) = haskey(node, name) ? node[name] : default

const KERN_NOTE_VALUES = Dict("long" => "00", "breve" => "0", "whole" => "1", "half" => "2", "quarter" => "4",
	"eighth" => "8", "16th" => "16", "32nd" => "32", "64th" => "64", "128th" => "128", "256th" => "256",
	"512th" => "512", "1024th" => "1024")

"""A pitch in `**kern`: middle C (C4) is `c`, the octave above `cc`, the one below `C`; sharps `#`, flats `-`, and `n` for a natural written out."""
function kern_pitch(step::AbstractString, octave::Integer, alter::Real, natural::Bool)
	letter = octave >= 4 ? lowercase(step) : uppercase(step)
	semitones = round(Int, alter)
	repeat(letter, octave >= 4 ? octave - 3 : 4 - octave) *
		(semitones > 0 ? "#"^semitones : semitones < 0 ? "-"^(-semitones) : natural ? "n" : "")
end

const KERN_ARTICULATIONS = Dict("staccato" => "'", "staccatissimo" => "`", "accent" => "^", "tenuto" => "~")

"""The `**kern` token of the MusicXML `note`, which lasts `duration` crotchets."""
function kern_note(note::EzXML.Node, duration::Rational{Int})
	grace = xml_child(note, "grace")
	dots = count(e -> EzXML.nodename(e) == "dot", EzXML.eachelement(note))
	recip = if grace === nothing
		kern_recip(duration; dots = max(dots, 2))
	else
		get(KERN_NOTE_VALUES, something(xml_child_text(note, "type"), "eighth"), "8") * "."^dots
	end
	pitch = xml_child(note, "pitch")
	unpitched = xml_child(note, "unpitched")
	token = if pitch !== nothing
		alter = xml_child_text(pitch, "alter")
		kern_pitch(strip(xml_child_text(pitch, "step")), parse(Int, strip(xml_child_text(pitch, "octave"))),
			alter === nothing ? 0 : parse(Float64, alter), something(xml_child_text(note, "accidental"), "") == "natural")
	elseif unpitched !== nothing && xml_child(unpitched, "display-step") !== nothing
		kern_pitch(strip(xml_child_text(unpitched, "display-step")), parse(Int, strip(xml_child_text(unpitched, "display-octave"))), 0, false)
	else
		"r"
	end
	starts, stops = false, false
	for tie in EzXML.eachelement(note)
		EzXML.nodename(tie) == "tie" || continue
		starts |= tie["type"] == "start"
		stops |= tie["type"] == "stop"
	end
	before, after = starts && !stops ? "[" : "", starts && stops ? "_" : stops ? "]" : ""
	marks = grace === nothing ? "" : xml_attribute(grace, "slash", "no") == "yes" ? "q" : "qq"
	notations = xml_child(note, "notations")
	if notations !== nothing
		for n in EzXML.eachelement(notations)
			name = EzXML.nodename(n)
			if name == "slur"
				n["type"] == "start" && (before = "(" * before)
				n["type"] == "stop" && (after *= ")")
			elseif name == "fermata"
				marks *= ";"
			elseif name == "articulations"
				for a in EzXML.eachelement(n)
					marks *= get(KERN_ARTICULATIONS, EzXML.nodename(a), "")
				end
			end
		end
	end
	stem = xml_child_text(note, "stem")
	marks *= stem == "up" ? "/" : stem == "down" ? "\\" : ""
	for beam in EzXML.eachelement(note)
		EzXML.nodename(beam) == "beam" || continue
		kind = strip(EzXML.nodecontent(beam))
		marks *= kind == "begin" ? "L" : kind == "end" ? "J" : kind == "forward hook" ? "K" : kind == "backward hook" ? "k" : ""
	end
	hidden = xml_attribute(note, "print-object", "yes") == "no" ? "yy" : ""
	before * recip * token * marks * after * hidden
end

"""The `**kern` clef of a MusicXML `clef`, as `*clefG2`, `*clefGv2` an octave down, `*clefX` for percussion; `nothing` for none."""
function kern_clef(clef::EzXML.Node)
	sign = strip(something(xml_child_text(clef, "sign"), ""))
	sign == "percussion" && return "*clefX"
	sign in ("G", "F", "C") || return nothing
	line = xml_child_text(clef, "line")
	change = xml_child_text(clef, "clef-octave-change")
	octaves = change === nothing ? 0 : parse(Int, strip(change))
	"*clef" * sign * (octaves < 0 ? "v"^(-octaves) : "^"^octaves) *
		(line === nothing ? (sign == "G" ? "2" : sign == "F" ? "4" : "3") : strip(line))
end

"""The `**kern` key signature of a MusicXML `key` of `fifths`, as `*k[f#c#]`; `nothing` for a key without fifths."""
function kern_key(key::EzXML.Node)
	fifths = xml_child_text(key, "fifths")
	fifths === nothing && return nothing
	n = parse(Int, strip(fifths))
	"*k[" * join((n >= 0 ? ("f#", "c#", "g#", "d#", "a#", "e#", "b#") : ("b-", "e-", "a-", "d-", "g-", "c-", "f-"))[1:min(abs(n), 7)]) * "]"
end

"""The `**kern` time signature of a MusicXML `time`, as `*M3/4`; `nothing` for a bar without metre."""
function kern_meter(time::EzXML.Node)
	beats, beat_type = xml_child_text(time, "beats"), xml_child_text(time, "beat-type")
	beats === nothing || beat_type === nothing ? nothing : "*M" * strip(beats) * "/" * strip(beat_type)
end

"""An event of a voice in a bar: when it starts from the start of the bar, `order` -k for the k-th grace note before that moment, 0 otherwise."""
mutable struct KernEvent
	onset::Rational{Int}
	order::Int
	duration::Rational{Int}
	token::String
end

"""A bar of a part: its number, its length in crotchets, its events by stave and voice, its changes of clef, key and metre, its barlines."""
mutable struct KernBar
	number::String
	length::Rational{Int}
	voices::Vector{Tuple{Int, Any, Vector{KernEvent}}}
	changes::Vector{Tuple{Rational{Int}, Int, Int, String}}  # (onset, stave or 0 for all, kind 1 clef 2 key 3 metre, token)
	left::String
	right::String
end

"""
The voices of a stave in a bar as layers, each a sequence of events that lasts the whole bar: the voices in the order
of their numbers, a voice whose notes overlap spread over two layers, grace notes before the note they lead to, and
the times nothing sounds filled with hidden rests (`ryy`).
"""
function kern_layers(bar::KernBar, stave::Int, length_of::Rational{Int})
	voices = [(key, events) for (s, key, events) in bar.voices if s == stave]
	number(key) = key[1] == :voice ? something(tryparse(Int, key[2]), typemax(Int)) : typemax(Int)
	sort!(voices; by = v -> number(v[1]))  # stable: voices without numbers in the order they appear
	layers = Vector{KernEvent}[]
	for (_, events) in voices
		own = Vector{KernEvent}[]
		for e in events
			layer = findfirst(l -> isempty(l) || last(l).onset + last(l).duration <= e.onset, own)
			layer === nothing && (push!(own, KernEvent[]); layer = length(own))
			push!(own[layer], e)
		end
		append!(layers, own)
	end
	isempty(layers) && push!(layers, KernEvent[])
	for layer in layers
		graces = 0
		for i in length(layer):-1:1  # the grace notes before a note, counted back from it
			if layer[i].duration == 0
				graces += 1
				layer[i].order = -graces
			else
				graces = 0
			end
		end
		filled, now = KernEvent[], 0 // 1
		for e in layer
			e.onset > now && push!(filled, KernEvent(now, 0, e.onset - now, kern_recip(e.onset - now) * "ryy"))
			push!(filled, e)
			now = max(now, e.onset + e.duration)
		end
		now < length_of && push!(filled, KernEvent(now, 0, length_of - now, kern_recip(length_of - now) * "ryy"))
		empty!(layer)
		append!(layer, filled)
	end
	layers
end

"""
A barline between two bars in `**kern`: `=` and the number of the next bar, with the repeat signs (`:|!`, `!|:`) or the
double bar (`||`, `|!`) of the two; after the last bar, `==` for a final double bar and `=` for another.
"""
function kern_barline(previous::KernBar, next::Union{KernBar, Nothing})
	next === nothing && return previous.right == "light-heavy" ? "==" : previous.right == "backward" ? "=:|!" : "="
	number = !isempty(next.number) && all(isdigit, next.number) ? next.number : ""
	right, left = previous.right, next.left
	"=" * number * (right == "backward" && left == "forward" ? ":|!|:" : right == "backward" ? ":|!" :
		left == "forward" ? "!|:" : right == "light-heavy" ? "|!" : right == "light-light" ? "||" :
		right == "heavy-heavy" ? "!!" : "")
end

"""
	music_xml_kern(path) -> String

The MusicXML score `path` (.musicxml, .xml, or compressed .mxl) in `**kern`, the encoding of the Humdrum toolkit: a
spine for each stave, the lowest stave of the last part on the left and the highest of the first on the right, each
headed by `*part` and `*staff` with their numbers from the top of the score; within a bar, a sub-spine for each voice of
the stave, split (`*^`) and joined (`*v`) at the start of the bar; a line for each moment at which a note, a rest or a
change of clef, key or metre starts, in the times of [`music_xml_timeline`](@ref).

Written: notes (their pitch as written, accidentals as sounding, `n` for a natural written out), rests, chords, grace
notes (`q` with a slash, `qq` without), durations, tuplets included, as the number of such notes in a semibreve, ties,
slurs, beams, stems, staccato, staccatissimo, accents, tenuto and fermatas, clefs, key and time signatures, barlines
with their numbers, repeat signs and double bars, and notes and rests the score hides (`yy`). The times in a voice when
nothing sounds, as after a `forward`, are hidden rests. A note without a voice is in the layer its bar's `backup`
elements put it in. Left out: lyrics, chord symbols, dynamics, words, tempos, ornaments but the fermata, tremolos (the
notes are written as the file writes them) and transposition.
"""
music_xml_kern(path::AbstractString) = music_xml_kern(music_xml_document(path), path)

"""The `**kern` of a MusicXML `document` already read, `path` naming it in errors."""
function music_xml_kern(document::EzXML.Document, path::AbstractString)
	timeline = music_xml_timeline(document, path)
	root = EzXML.root(document)
	parts = [p for p in EzXML.eachelement(root) if EzXML.nodename(p) == "part"]
	isempty(parts) && throw(ArgumentError("$(path) has no part."))
	bars = [KernBar[] for _ in parts]
	staves = ones(Int, length(parts))
	row = 0
	for (k, p) in enumerate(parts)
		start = 0 // 1
		for m in EzXML.eachelement(p)
			EzXML.nodename(m) == "measure" || continue
			bar = KernBar(xml_attribute(m, "number", ""), 0 // 1, Tuple{Int, Any, Vector{KernEvent}}[], Tuple{Rational{Int}, Int, Int, String}[], "", "")
			finish, backups = start, 0
			latest = nothing  # the event a chord note joins
			for e in EzXML.eachelement(m)
				row += 1
				tag, at, length_of = timeline.kind[row], timeline.onset[row] - start, timeline.duration[row]
				if tag == "note"
					chord = xml_child(e, "chord") !== nothing
					chord || (finish = max(finish, start + at + length_of))
					token = kern_note(e, length_of)
					if chord && latest !== nothing
						latest.token *= " " * token
						continue
					end
					stave = something(tryparse(Int, strip(something(xml_child_text(e, "staff"), "1"))), 1)
					staves[k] = max(staves[k], stave)
					voice = xml_child_text(e, "voice")
					key = voice === nothing ? (:layer, backups) : (:voice, strip(voice))
					i = findfirst(v -> v[1] == stave && v[2] == key, bar.voices)
					i === nothing && (push!(bar.voices, (stave, key, KernEvent[])); i = length(bar.voices))
					latest = KernEvent(at, 0, length_of, token)
					push!(bar.voices[i][3], latest)
				elseif tag == "backup"
					backups += 1
				elseif tag == "forward"
					finish = max(finish, start + at + length_of)
				elseif tag == "attributes"
					n = xml_child_text(e, "staves")
					n === nothing || (staves[k] = max(staves[k], parse(Int, strip(n))))
					for c in EzXML.eachelement(e)
						name = EzXML.nodename(c)
						token = name == "clef" ? kern_clef(c) : name == "key" ? kern_key(c) : name == "time" ? kern_meter(c) : nothing
						token === nothing && continue
						stave = name == "time" ? 0 : parse(Int, xml_attribute(c, "number", "0"))
						push!(bar.changes, (at, stave, name == "clef" ? 1 : name == "key" ? 2 : 3, token))
					end
				elseif tag == "barline"
					style = xml_child_text(e, "bar-style")
					repeat = xml_child(e, "repeat")
					sign = repeat === nothing ? something(style, "") : repeat["direction"]
					xml_attribute(e, "location", "right") == "left" ? (bar.left = sign) : (bar.right = sign)
				end
			end
			bar.length = finish - start
			push!(bars[k], bar)
			start = finish
		end
	end

	# The spines, left to right: the parts from the last, each from its lowest stave
	spines = [(k, s) for k in reverse(eachindex(parts)) for s in staves[k]:-1:1]
	first_stave = cumsum([0; staves[1:end - 1]])
	lines = String[]
	emit(tokens) = push!(lines, join(tokens, '\t'))
	emit(fill("**kern", length(spines)))
	emit(["*part$(k)" for (k, _) in spines])
	emit(["*staff$(first_stave[k] + s)" for (k, s) in spines])
	counts = ones(Int, length(spines))  # the sub-spines of each spine
	nbars = maximum(length, bars)
	empty_bar = KernBar("", 0 // 1, Tuple{Int, Any, Vector{KernEvent}}[], Tuple{Rational{Int}, Int, Int, String}[], "", "")
	bar_of(k, i) = i <= length(bars[k]) ? bars[k][i] : empty_bar
	for i in 1:nbars
		length_of = maximum(k -> bar_of(k, i).length, eachindex(parts))
		if i > 1
			barline = kern_barline(bar_of(1, i - 1), bar_of(1, i))
			emit([barline for (j, _) in enumerate(spines) for _ in 1:counts[j]])
		end
		layers = [kern_layers(bar_of(k, i), s, length_of) for (k, s) in spines]
		# The changes at the start of the bar, on the sub-spines of the bar before, then those within it, with the notes
		changes(at) = [(kind, j, token) for (j, (k, s)) in enumerate(spines) for (onset, stave, kind, token) in bar_of(k, i).changes
			if onset == at && (stave == 0 || stave == s)]
		for kind in 1:3
			found = [(j, token) for (c, j, token) in changes(0 // 1) if c == kind]
			isempty(found) && continue
			emit([something(get(Dict(found), j, nothing), "*") for (j, _) in enumerate(spines) for _ in 1:counts[j]])
		end
		for (j, layer) in enumerate(layers)
			while counts[j] < length(layer)  # split the last sub-spine
				emit([j2 == j && l == counts[j] ? "*^" : "*" for (j2, _) in enumerate(spines) for l in 1:counts[j2]])
				counts[j] += 1
			end
			if counts[j] > length(layer)  # join the last sub-spines into one
				emit([j2 == j && l >= length(layer) ? "*v" : "*" for (j2, _) in enumerate(spines) for l in 1:counts[j2]])
				counts[j] = length(layer)
			end
		end
		moments = Dict{Tuple{Rational{Int}, Int}, Dict{Tuple{Int, Int}, String}}()
		for (j, layer) in enumerate(layers), (l, layer_events) in enumerate(layer), e in layer_events
			get!(moments, (e.onset, e.order), Dict{Tuple{Int, Int}, String}())[(j, l)] = e.token
		end
		within = Dict{Tuple{Rational{Int}, Int}, Vector{Tuple{Int, String}}}()
		for (j, (k, s)) in enumerate(spines), (onset, stave, kind, token) in bar_of(k, i).changes
			onset > 0 && (stave == 0 || stave == s) && push!(get!(within, (onset, kind), Tuple{Int, String}[]), (j, token))
		end
		for at in sort!(unique([[(t, 0, o) for (t, o) in keys(moments)]; [(t, 1, k) for (t, k) in keys(within)]]);
				by = x -> (x[1], x[2] == 1 ? -1000 + x[3] : x[3]))
			if at[2] == 1
				found = Dict(within[(at[1], at[3])])
				emit([something(get(found, j, nothing), "*") for (j, _) in enumerate(spines) for _ in 1:counts[j]])
			else
				tokens = moments[(at[1], at[3])]
				emit([get(tokens, (j, l), ".") for (j, _) in enumerate(spines) for l in 1:counts[j]])
			end
		end
	end
	emit([kern_barline(bar_of(1, nbars), nothing) for (j, _) in enumerate(spines) for _ in 1:counts[j]])
	emit([("*-") for (j, _) in enumerate(spines) for _ in 1:counts[j]])
	join(lines, '\n') * "\n"
end
