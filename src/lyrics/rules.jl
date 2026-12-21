# The lyric rules: the syllables of the lines of text read around the staves, which lines are lyrics, the stave and
# verse each belongs to, and the note each syllable is sung to. Written from the behaviour Audiveris' handbook describes
# (audiveris.github.io: lyric lines, their voice and verse, each syllable linked to a chord), not from its code. Hathor's
# own code, under the MIT licence of Hathor. The numbers are in rules.toml; the steps are an ordered list of functions,
# each of which can be replaced or removed, or a new one put among them.

"""
	Syllable

A syllable of the lyrics: its `text`; its place in its word, `syllabic`, `:single`, `:begin`, `:middle` or `:end`, as
MusicXML names them; whether an `extender` follows it; its `verse`; the line it was read on (`band`, its place among the
lines read), its `left` and `right` on the image and its `confidence` (the least of its characters'); the stave it is
sung on (`stave`, its place in the page's staves, 0 for none yet); and the note it is sung to (`note`, its place in the
page's notes, 0 for none).
"""
mutable struct Syllable
	text::String
	syllabic::Symbol
	extender::Bool
	verse::Int
	band::Int
	left::Float64
	right::Float64
	confidence::Float64
	stave::Int
	note::Int
end

Base.show(io::IO, s::Syllable) = print(io, "Syllable(", repr(s.text), ", ", s.syllabic, s.extender ? ", extender" : "",
	", verse ", s.verse, s.note == 0 ? "" : ", note $(s.note)", ")")

centre(s::Syllable) = (s.left + s.right) / 2

"""
	LyricState

What the lyric steps work on: the `page` read by the reader of music, the lines of text read (`lines`), and the
`syllables` the steps make, with for each line whether it is lyrics (`lyrics`), the stave it belongs to (`stave`, 0 for
none) and its verse (`verse`).
"""
mutable struct LyricState
	page::NotedPage
	lines::Vector{ReadBand}
	syllables::Vector{Syllable}
	lyrics::Vector{Bool}
	stave::Vector{Int}
	verse::Vector{Int}
end

LyricState(page::NotedPage, lines::Vector{ReadBand}) =
	LyricState(page, lines, Syllable[], fill(true, length(lines)), zeros(Int, length(lines)), zeros(Int, length(lines)))

"""
	LyricRules(; file = the rules.toml of Hathor, steps = LYRIC_STEPS)

The lyric rules: their numbers (`parameters`), read from the TOML `file`, and their `steps`, pairs of a name and a
function `f(state::LyricState, parameters::Dict)` called in order, each changing `state`. The default steps,
[`LYRIC_STEPS`](@ref): `:syllables` ([`cut_syllables!`](@ref)), `:lyric_lines` ([`keep_lyric_lines!`](@ref)),
`:staves` ([`assign_staves!`](@ref)), `:verses` ([`number_verses!`](@ref)) and `:notes` ([`tie_syllables!`](@ref)). A
step is replaced by giving a vector with another function under its name, and removed by leaving it out.
"""
struct LyricRules
	parameters::Dict{String, Any}
	steps::Vector{Pair{Symbol, Function}}
end

const LYRIC_RULES_FILE = joinpath(@__DIR__, "rules.toml")

LyricRules(; file::AbstractString = LYRIC_RULES_FILE, steps = LYRIC_STEPS) =
	LyricRules(TOML.parsefile(file), Pair{Symbol, Function}[s for s in steps])

Base.show(io::IO, r::LyricRules) = print(io, "LyricRules(", join(first.(r.steps), ", "), ")")

"""
	cut_syllables!(state, parameters)

The syllables of each line read: its characters (without those read where there is no ink, with `drop_uninked`) cut
at spaces into words, a word without a match of `syllable_pattern` (a letter) left out, and each word at the characters of
`hyphens` into syllables; a hyphen standing alone between two syllables joins them into one word, and a character of
`extenders` standing alone after a syllable gives it an extender. A first word matching `verse_number` is the line's
verse, not sung. Each syllable spans the characters it is made of, and its place in its word is `:single`, `:begin`,
`:middle` or `:end`.
"""
function cut_syllables!(state::LyricState, parameters::Dict)
	hyphens, extenders = Set(collect(parameters["hyphens"])), Set(collect(parameters["extenders"]))
	verse_number = Regex(parameters["verse_number"])
	syllable_pattern = Regex(parameters["syllable_pattern"])
	empty!(state.syllables)
	for (b, line) in enumerate(state.lines)
		# the words of the line: runs of characters between spaces, each with its characters' places
		words = Vector{Vector{Int}}()
		for k in eachindex(line.characters)
			c = line.characters[k]
			blank = isempty(strip(c))
			# a character read where the band has no ink is left out
			parameters["drop_uninked"] && !blank && !line.inked[k] && continue
			if blank
				isempty(words) || isempty(words[end]) || push!(words, Int[])
			else
				isempty(words) && push!(words, Int[])
				push!(words[end], k)
			end
		end
		filter!(!isempty, words)
		if !isempty(words) && occursin(verse_number, join(line.characters[words[1]]))
			state.verse[b] = parse(Int, match(r"[0-9]+", join(line.characters[words[1]])).match)
			popfirst!(words)
		end
		joined = false
		for word in words
			text = join(line.characters[word])
			if all(c -> c in hyphens, text)
				joined = true
				continue
			end
			if all(c -> c in extenders, text)
				isempty(state.syllables) || state.syllables[end].band != b || (state.syllables[end].extender = true)
				continue
			end
			# a word without a letter, as a bar line or a stray mark read as | or =, is not sung
			occursin(syllable_pattern, text) || continue
			# the word cut at its hyphens, each piece with its characters
			pieces = Vector{Vector{Int}}([Int[]])
			for k in word
				t = line.characters[k]
				length(t) == 1 && first(t) in hyphens ? push!(pieces, Int[]) : push!(pieces[end], k)
			end
			starts_joined = joined || isempty(pieces[1])
			ends_open = isempty(pieces[end])
			filter!(!isempty, pieces)
			for (p, piece) in enumerate(pieces)
				before = p > 1 || starts_joined
				after = p < length(pieces) || ends_open
				syllabic = before ? (after ? :middle : :end) : (after ? :begin : :single)
				if p == 1 && starts_joined && !isempty(state.syllables) && state.syllables[end].band == b
					previous = state.syllables[end]
					previous.syllabic = previous.syllabic === :single ? :begin : (previous.syllabic === :end ? :middle : previous.syllabic)
				end
				push!(state.syllables, Syllable(join(line.characters[piece]), syllabic, false, 0, b, minimum(line.left[piece]),
					maximum(line.right[piece]), minimum(line.confidence[piece]), 0, 0))
			end
			joined = false
		end
		# a hyphen standing alone at the end of the line: the word goes on in the next system
		if joined && !isempty(state.syllables) && state.syllables[end].band == b
			previous = state.syllables[end]
			previous.syllabic = previous.syllabic === :single ? :begin : (previous.syllabic === :end ? :middle : previous.syllabic)
		end
	end
	state
end

"""
	keep_lyric_lines!(state, parameters)

A line is lyrics when it has at least `min_syllables` syllables; the syllables of the other lines are dropped.
"""
function keep_lyric_lines!(state::LyricState, parameters::Dict)
	for b in eachindex(state.lines)
		state.lyrics[b] = count(s -> s.band == b, state.syllables) >= parameters["min_syllables"]
	end
	filter!(s -> state.lyrics[s.band], state.syllables)
	state
end

"""
	assign_staves!(state, parameters)

Each line of lyrics is sung on the stave over it, as lyrics are printed under their notes, when that stave has notes on
its system and the line's top lies at most `max_below` units under the stave's lowest line; a stave of a grand staff
takes none unless `grand_staff_lyrics`. Every syllable of the line takes its stave, and the syllables of a line that
belongs to no stave are dropped.
"""
function assign_staves!(state::LyricState, parameters::Dict)
	staves = state.page.staves
	piano = Set((s.system, s.part) for s in staves if s.staff == 2)
	for (b, line) in enumerate(state.lines)
		state.lyrics[b] || continue
		k = line.band.above
		k == 0 && continue
		s = staves[k]
		(s.system, s.part) in piano && !parameters["grand_staff_lyrics"] && continue
		sounding = any(n -> n.part == s.part && n.system == s.system && n.staff == s.staff && !n.rest, state.page.notes)
		sounding && (line.band.top - s.bottom) / s.unit <= parameters["max_below"] && (state.stave[b] = k)
	end
	for s in state.syllables
		s.stave = state.stave[s.band]
	end
	filter!(s -> s.stave != 0, state.syllables)
	state
end

"""
	number_verses!(state, parameters)

The verse of each line of lyrics: the number printed at its start, when it has one; otherwise its place among the
lines of its stave, from the top, the first 1. Every syllable of the line takes its verse.
"""
function number_verses!(state::LyricState, parameters::Dict)
	for k in unique(state.stave)
		k == 0 && continue
		lines = sort([b for b in eachindex(state.lines) if state.stave[b] == k && state.lyrics[b]]; by = b -> state.lines[b].band.top)
		for (v, b) in enumerate(lines)
			state.verse[b] == 0 && (state.verse[b] = v)
		end
	end
	for s in state.syllables
		s.verse = state.verse[s.band]
	end
	state
end

"""
	tie_syllables!(state, parameters)

The note each syllable is sung to. The notes that can take a syllable are those of its stave on its system that sound
(not rests), are not a chord's later notes, grace notes or the ends of ties. When they are placed on the image, the
syllables of each line and those notes are matched in order ([`monotone_match`](@ref)), the cost of a match the
distance in units from the middle of the syllable to the note, plus `slur_cost` for a note under a slur begun earlier,
and a syllable left without a note costing `unplaced_cost`; the notes left over are those of melismas. When they are
not placed, the syllables take the notes in order, skipping the notes under a slur begun earlier.
"""
function tie_syllables!(state::LyricState, parameters::Dict)
	page = state.page
	for b in eachindex(state.lines)
		k = state.stave[b]
		(k == 0 || !state.lyrics[b]) && continue
		s = page.staves[k]
		mine = [i for i in eachindex(state.syllables) if state.syllables[i].band == b]
		sort!(mine; by = i -> centre(state.syllables[i]))
		notes = [i for i in eachindex(page.notes) if (n = page.notes[i]; n.part == s.part && n.system == s.system &&
			n.staff == s.staff && !n.rest && !n.chord && !n.grace && !n.tied)]
		isempty(notes) && continue
		if all(i -> !isnan(page.notes[i].x), notes)
			sort!(notes; by = i -> page.notes[i].x)
			matched = monotone_match(length(mine), length(notes), (a, c) -> abs(centre(state.syllables[mine[a]]) -
				page.notes[notes[c]].x) / s.unit + (page.notes[notes[c]].slurred ? parameters["slur_cost"] : 0.0),
				parameters["unplaced_cost"])
			for (a, c) in enumerate(matched)
				c == 0 || (state.syllables[mine[a]].note = notes[c])
			end
		else
			free = [i for i in notes if !page.notes[i].slurred]
			for (a, i) in enumerate(mine)
				a <= length(free) && (state.syllables[i].note = free[a])
			end
		end
	end
	state
end

"""
	LYRIC_STEPS

The default steps of [`LyricRules`](@ref), in order: `:syllables`, `:lyric_lines`, `:staves`, `:verses` and `:notes`.
"""
const LYRIC_STEPS = Pair{Symbol, Function}[:syllables => cut_syllables!, :lyric_lines => keep_lyric_lines!,
	:staves => assign_staves!, :verses => number_verses!, :notes => tie_syllables!]

"""
	apply_lyric_rules(rules, page, lines) -> LyricState

The steps of `rules` applied in order to the `lines` read around the staves of `page`.
"""
function apply_lyric_rules(rules::LyricRules, page::NotedPage, lines::Vector{ReadBand})
	state = LyricState(page, lines)
	for (_, step) in rules.steps
		step(state, rules.parameters)
	end
	state
end
