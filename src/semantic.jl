# From what a stave shows to what it means: PrIMuS's agnostic encoding (each symbol's shape and its place on the stave)
# turned into its semantic encoding (clefs, key and time signatures, and each note's pitch and duration), by the rules
# of modern notation. A place on the stave is a line (L1 the lowest of the five, L5 the highest) or a space (S1 between
# L1 and L2, S0 below L1), and those beyond the stave are counted on: L0, S-1, L6, S6 and so on.

"""The step of a place on the stave, `L1` 0, `S1` 1, `L2` 2 and so on: lines even, spaces odd, `S0` -1, `L0` -2."""
function stave_step(place::AbstractString)
	m = match(r"^([LS])(-?\d+)$", place)
	m === nothing && throw(ArgumentError("$(repr(place)) is not a place on the stave."))
	k = parse(Int, m[2])
	m[1] == "L" ? 2k - 2 : 2k - 1
end

"""A token of the agnostic encoding split into its symbol and its place, as `("note.quarter", "L4")`; a symbol without a place has `""`."""
function symbol_and_place(token::AbstractString)
	m = match(r"^(.*)-([LS]-?\d+)$", token)
	m === nothing ? (String(token), "") : (String(m[1]), String(m[2]))
end

const LETTERS = "CDEFGAB"

"""The diatonic number (seven a octave, C4 = 28) of the note a clef's sign stands for on its line: G4, C4 or F3."""
const CLEF_NOTES = Dict('G' => 4 * 7 + 4, 'C' => 4 * 7 + 0, 'F' => 3 * 7 + 3)

"""The major keys of 0 to 7 sharps and of 0 to 7 flats."""
const SHARP_KEYS = ["CM", "GM", "DM", "AM", "EM", "BM", "F#M", "C#M"]
const FLAT_KEYS = ["CM", "FM", "BbM", "EbM", "AbM", "DbM", "GbM", "CbM"]

"""The duration of a note or rest of `beams` beams, from none to five."""
const BEAMED = ["quarter", "eighth", "sixteenth", "thirty_second", "sixty_fourth", "hundred_twenty_eighth"]

"""A note, grace note or rest of the semantic encoding, before its dots and pause are known."""
mutable struct Event
	kind::String
	pitch::String
	duration::String
	dots::Int
	pause::Bool
end

function event_token(e::Event)
	tail = e.duration * "."^e.dots * (e.pause ? "_fermata" : "")
	e.kind == "rest" ? "rest-" * tail : e.kind * "-" * e.pitch * "_" * tail
end

"""The duration of a note's or rest's symbol, as `note.beamedLeft2`: its own (`quarter`), or that of its beams (`sixteenth`)."""
function symbol_duration(name::AbstractString)
	m = match(r"^beamed(?:Left|Right|Both)(\d)$", name)
	m === nothing ? String(name) : BEAMED[parse(Int, m[1]) + 1]
end

"""
	semantic_tokens(agnostic) -> Vector{String}

The semantic encoding of a stave from its agnostic encoding, as PrIMuS writes them (Calvo-Zaragoza and Rizo, 2018), by
the rules of modern notation:

- a clef (`clef.G-L2`) is `clef-G2`, the line it is on; the note of each place on the stave follows from it;
- the sharps or flats after the clef that starts the stave are its key signature (`keySignature-EbM`), which a note of
  their letters takes, in every octave; a clef in the middle of a stave keeps the key, without a key signature, and
  an accidental after it is a note's;
- the numbers on lines 4 and 2 are a time signature (`timeSignature-3/4`), the signs C and C/ the common and cut ones;
- a note's pitch is the note of its place, altered by the accidental before it, which holds for that note in that
  octave to the bar line, else by the key signature; its duration is its shape's, or that of its beams;
- dots after a note or rest lengthen it (`note-E4_eighth.`), and a pause (`fermata.above`), drawn before it, is its
  own (`rest-half_fermata`);
- the digits in space 5 before a multi-bar rest are its number of bars (`multirest-13`);
- a tie (`slur.start`, then `slur.end`) is `tie` where it starts, and a bar line `barline`.

A note in a beam group drawn without a beam (`note.beamedRight0`) is taken as a crotchet, and only the key signature
drawn after the first clef is read: in PrIMuS as published ([`primus_staves`](@ref) with `corrected = false`) such
notes are also minims, semibreves or a breve, and 9 staves have a key signature their image does not show, which the
agnostic encoding cannot tell apart; PrIMuS corrected gives those notes their duration's shape and leaves those
staves out, and its semantic encoding then follows from its agnostic one. A symbol of no rule is written `?` and
itself.
"""
function semantic_tokens(agnostic::AbstractVector{<:AbstractString})
	out = Any[]
	clef_step, clef_note = 2, CLEF_NOTES['G']
	key = Dict{Char, Int}()
	bar = Dict{Tuple{Char, Int}, Int}()
	accidental = nothing          # the alteration and step of an accidental waiting for its note
	multirest = ""                # the digits of a multi-bar rest's number
	numerator = nothing           # the upper number of a time signature
	pause = false                 # a pause drawn before the next note or rest
	last_event = nothing
	signature = nothing           # the sharps and flats after the first clef: (sharps, flats)
	flush_signature!() = begin
		if signature !== nothing
			sharps, flats = signature
			empty!(key)
			for c in LETTERS[[4, 1, 5, 2, 6, 3, 7][1:sharps]]; key[c] = 1; end
			for c in LETTERS[[7, 3, 6, 2, 5, 1, 4][1:flats]]; key[c] = -1; end
			name = flats > 0 ? FLAT_KEYS[flats + 1] : SHARP_KEYS[sharps + 1]
			sharps + flats > 0 && push!(out, "keySignature-" * name)
			signature = nothing
		end
	end
	started = false
	for token in agnostic
		name, place = symbol_and_place(token)
		if signature !== nothing && startswith(name, "accidental.")
			sharps, flats = signature
			signature = name == "accidental.sharp" ? (sharps + 1, flats) : name == "accidental.flat" ? (sharps, flats + 1) : signature
			continue
		end
		flush_signature!()
		if startswith(name, "clef.")
			clef = name[end]
			clef_step, clef_note = stave_step(place), CLEF_NOTES[clef]
			push!(out, "clef-" * clef * string(div(stave_step(place), 2) + 1))
			started || (signature = (0, 0))
			empty!(bar)
		elseif startswith(name, "accidental.")
			accidental = (name == "accidental.sharp" ? 1 : name == "accidental.flat" ? -1 : 0, stave_step(place))
		elseif startswith(name, "digit.")
			number = name[7:end]
			if place == "S5"
				multirest *= number
			elseif place == "L4"
				numerator = number
			elseif place == "L2" && numerator !== nothing
				push!(out, "timeSignature-" * numerator * "/" * number)
				numerator = nothing
			else
				push!(out, "?" * token)
			end
		elseif startswith(name, "metersign.")
			push!(out, "timeSignature-" * name[11:end])
		elseif name == "multirest"
			push!(out, "multirest-" * (isempty(multirest) ? "1" : multirest))
			multirest = ""
		elseif startswith(name, "note.") || startswith(name, "gracenote.") || startswith(name, "rest.")
			kind, shape = split(name, '.'; limit = 2)
			pitch = ""
			if kind != "rest"
				step = stave_step(place)
				diatonic = clef_note + step - clef_step
				letter, octave = LETTERS[mod(diatonic, 7) + 1], fld(diatonic, 7)
				if accidental !== nothing && accidental[2] == step
					bar[(letter, octave)] = accidental[1]
				end
				alteration = get(bar, (letter, octave), get(key, letter, 0))
				pitch = string(letter, alteration > 0 ? "#"^alteration : alteration < 0 ? "b"^(-alteration) : "", octave)
			end
			accidental = nothing
			last_event = Event(String(kind), pitch, symbol_duration(shape), 0, pause)
			pause = false
			push!(out, last_event)
		elseif name == "dot"
			last_event === nothing ? push!(out, "?" * token) : (last_event.dots += 1)
		elseif startswith(name, "fermata.")
			pause = true
		elseif name == "slur.start"
			push!(out, "tie")
		elseif name == "slur.end"
		elseif name == "barline"
			push!(out, "barline")
			empty!(bar)
		else
			push!(out, "?" * token)
		end
		started = true
	end
	flush_signature!()
	String[t isa Event ? event_token(t) : t for t in out]
end
