# License: AGPL-3.0, with the homr app permission.
#
# Ported from homr (https://github.com/liebharc/homr, commit 59b18cc), Copyright Christian Liebhardt and contributors,
# GNU Affero General Public License 3.0, with the homr app permission (LICENSE_EXCEPTION.md of homr):
# homr/music_xml/model.py and mapping.py, as the generator uses them.
#
# homr's model of a MusicXML score, which the builder lays the symbols of each voice out into, the passes complete
# (voices, ties, accidentals, stems, beams, tuplets) and the writer writes: parts of measures, each measure a list of
# items, notes and the attributes, directions and bar lines between them. A note knows when it starts in its
# measure (in divisions of a crotchet); the writer adds the backups and forwards between voices.

# --- Notes ---------------------------------------------------------------------------------------------------------

abstract type HomrXMLItem end

"""A pitch: its step (C to B), its octave and its alteration in semitones (nothing for none written)."""
mutable struct HomrXMLPitch
	step::String
	octave::String
	alter::Union{Nothing, Int}
end

"""`Pitch.key`: the pitch as text, by which two notes are compared."""
homr_key(p::HomrXMLPitch) = "$(p.step)|$(p.alter === nothing ? "" : p.alter)|$(p.octave)"

"""A slur on a note: its type (start, stop) and its number (the staff)."""
struct HomrXMLSlur
	type::String
	number::Union{Nothing, Int}
end

"""
A note or a rest (`Note`): its staff and voice, its pitch (nothing for a rest), whether it is a chord note, a grace
note or a rest that fills its measure, its duration (in divisions), type, dots, accidental, tuplet (actual and normal
notes), the position the Transformer gave it (`upper2`...; nothing for a rest that fills a measure), its beams and
stem, and its notations (ties, fermatas and arpeggios, tuplets, articulations, ornaments, slurs, a tremolo); its place
on the photograph; and its start in its measure, in divisions.
"""
mutable struct HomrXMLNote <: HomrXMLItem
	staff::Int
	voice::Int
	pitch::Union{Nothing, HomrXMLPitch}
	is_chord::Bool
	is_grace::Bool
	is_measure_rest::Bool
	duration::Union{Nothing, Int}
	type::Union{Nothing, String}
	dots::Int
	accidental::Union{Nothing, String}
	time_modification::Union{Nothing, NTuple{2, Int}}
	position::Union{Nothing, String}
	beam_state::Union{Nothing, String}   # the primary beam as the Transformer read it
	beams::Vector{Tuple{Int, String}}
	stem::Union{Nothing, String}
	has_tremolo::Bool
	ties::Vector{String}
	direct::Vector{String}               # notations written as they are, such as fermata
	tuplets::Vector{String}
	articulations::Vector{String}
	ornaments::Vector{String}
	slurs::Vector{HomrXMLSlur}
	image_position::Union{Nothing, NTuple{2, Int}}
	start::Int
end

HomrXMLNote(staff::Int, voice::Int; pitch = nothing, is_chord::Bool = false, is_grace::Bool = false,
	is_measure_rest::Bool = false, duration = nothing, start::Int = 0) =
	HomrXMLNote(staff, voice, pitch, is_chord, is_grace, is_measure_rest, duration, nothing, 0, nothing, nothing, nothing,
		nothing, Tuple{Int, String}[], nothing, false, String[], String[], String[], String[], String[], HomrXMLSlur[],
		nothing, start)

homr_end(n::HomrXMLNote) = n.start + something(n.duration, 0)
homr_is_rest(n::HomrXMLNote) = n.pitch === nothing
homr_is_second_voice(n::HomrXMLNote) = endswith(something(n.position, ""), "2")

# --- Attributes, directions and bar lines --------------------------------------------------------------------------

abstract type HomrXMLAttribute <: HomrXMLItem end

struct HomrXMLClef <: HomrXMLAttribute
	staff::Int
	sign::String
	line::String
	octave_change::Int
	time::Int
end

"""A key signature, for all staves when `staff` is nothing."""
struct HomrXMLKey <: HomrXMLAttribute
	fifths::Int
	staff::Union{Nothing, Int}
	time::Int
end

struct HomrXMLTime <: HomrXMLAttribute
	beats::String
	beat_type::String
	time::Int
end

struct HomrXMLMultipleRest <: HomrXMLAttribute
	measures::Int
	time::Int
end

"""Whether a staff of the part is printed, from here on."""
struct HomrXMLStaffDetails <: HomrXMLAttribute
	staff::Int
	print_object::Bool
	time::Int
end

"""Dynamics: each mark's tag and its text (nothing for one that is its tag, such as `mp`)."""
struct HomrXMLDynamics <: HomrXMLItem
	staff::Int
	marks::Vector{Tuple{String, Union{Nothing, String}}}
	time::Int
end

struct HomrXMLOctaveShift <: HomrXMLItem
	staff::Int
	type::String
	placement::String
	time::Int
end

struct HomrXMLMetronome <: HomrXMLItem
	per_minute::Int
	tempo::Int
	time::Int
end

struct HomrXMLNewSystem <: HomrXMLItem
	time::Int
end

struct HomrXMLBarStyle
	style::String
end

struct HomrXMLEnding
	type::String
	number::Int
end

struct HomrXMLRepeat
	direction::String
end

"""A bar line at the left or the right of its measure, with its style, ending and repeat."""
struct HomrXMLBarline <: HomrXMLItem
	location::String
	children::Vector{Union{HomrXMLBarStyle, HomrXMLEnding, HomrXMLRepeat}}
	time::Int
end

HomrXMLBarline(location::String) = HomrXMLBarline(location, Union{HomrXMLBarStyle, HomrXMLEnding, HomrXMLRepeat}[], 0)

"""When an item comes in its measure, in divisions."""
homr_time(n::HomrXMLNote) = n.start
homr_time(item::HomrXMLItem) = item.time

# --- Measures and parts --------------------------------------------------------------------------------------------

"""A measure: its number and items; `is_rest_filler` for one added for a multi-measure rest, whose voices stay."""
mutable struct HomrXMLMeasure
	number::Int
	items::Vector{HomrXMLItem}
	is_rest_filler::Bool
end

HomrXMLMeasure(number::Int; is_rest_filler::Bool = false) = HomrXMLMeasure(number, HomrXMLItem[], is_rest_filler)

homr_notes(m::HomrXMLMeasure) = HomrXMLNote[i for i in m.items if i isa HomrXMLNote]
homr_has_notes(m::HomrXMLMeasure) = any(i -> i isa HomrXMLNote, m.items)

"""`Measure.chords`: the notes, a chord as one list."""
function homr_chords(m::HomrXMLMeasure)
	result = Vector{HomrXMLNote}[]
	for n in homr_notes(m)
		n.is_chord && !isempty(result) ? push!(result[end], n) : push!(result, [n])
	end
	result
end

"""`Measure.end`: where the last note ends."""
homr_end(m::HomrXMLMeasure) = maximum(homr_end, homr_notes(m); init = 0)

"""`Measure.barline`: the measure's bar line at `location`, added when it has none."""
function homr_barline!(m::HomrXMLMeasure, location::String)
	for i in m.items
		i isa HomrXMLBarline && i.location == location && return i
	end
	b = HomrXMLBarline(location)
	push!(m.items, b)
	b
end

"""A part: its id, whether it has two staves, its measures and its divisions of a crotchet."""
mutable struct HomrXMLPart
	id::String
	has_two_staves::Bool
	measures::Vector{HomrXMLMeasure}
	divisions::Int
end

HomrXMLPart(id::String, has_two_staves::Bool) = HomrXMLPart(id, has_two_staves, HomrXMLMeasure[], 0)

# --- Symbols to MusicXML (mapping.py) ------------------------------------------------------------------------------

"""Each articulation of the Transformer: the element of `<notations>` it goes in ("" for one of its own) and its tag."""
const HOMR_ARTICULATIONS = Dict(
	"fermata" => ("", "fermata"), "arpeggiate" => ("", "arpeggiate"), "accent" => ("articulations", "accent"),
	"accentStrong" => ("articulations", "strong-accent"), "mordent" => ("articulations", "mordent"),
	"staccato" => ("articulations", "staccato"), "staccatissimo" => ("articulations", "staccatissimo"),
	"tenuto" => ("articulations", "tenuto"), "breathMark" => ("articulations", "breath-mark"),
	"caesura" => ("articulations", "caesura"), "doit" => ("articulations", "doit"),
	"trill" => ("ornaments", "trill-mark"), "turn" => ("ornaments", "inverted-turn"), "tremolo" => ("ornaments", "tremolo"))

const HOMR_BEAMS = Dict("beamStart" => "begin", "beamContinue" => "continue", "beamStop" => "end")
const HOMR_BEAMS_PER_TYPE = Dict("eighth" => 1, "16th" => 2, "32nd" => 3, "64th" => 4, "128th" => 5)
const HOMR_DURATION_NAMES = Dict(0 => "breve", 1 => "whole", 2 => "half", 4 => "quarter", 8 => "eighth", 16 => "16th",
	32 => "32nd", 64 => "64th", 128 => "128th")
const HOMR_LIFT_TO_ALTER = Dict("N" => 0, "#" => 1, "##" => 2, "b" => -1, "bb" => -2)
const HOMR_ALTER_TO_ACCIDENTAL = Dict(1 => "sharp", -1 => "flat", 0 => "natural", 2 => "double-sharp", -2 => "flat-flat")
const HOMR_BAR_STYLES = Dict("bolddoublebarline" => "heavy-heavy", "doublebarline" => "light-light")
