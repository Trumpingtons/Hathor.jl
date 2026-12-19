# License: AGPL-3.0, with the homr app permission.
#
# Ported from homr (https://github.com/liebharc/homr, commit 59b18cc), Copyright Christian Liebhardt and contributors,
# GNU Affero General Public License 3.0, with the homr app permission (LICENSE_EXCEPTION.md of homr):
# homr/staff_parsing.py (parse_staff_image), staff_parsing_tromr.py and the mappings of main.py (to_input_image).
#
# Each stave image of a page read by homr's Transformer, and each symbol it reads placed on the photograph: the point
# of the stave image its attention looked at, taken back through the stave image to the page, and from the page to the
# photograph.

"""
`to_input_image`: the place in the photograph of a point (x, y) of the prepared page (pixels from 0): the page's
scaling to 1920 pixels wide undone, then its cut to the sheet of paper.
"""
function homr_to_photo(page::HomrPage, point::NTuple{2, Real})
	width, height = size(page.grey)
	(point[1] * page.cropped[1] / width + page.offset[1], point[2] * page.cropped[2] / height + page.offset[2])
end

"""
What homr reads on one stave image: its symbols ([`HomrToken`](@ref)), each with its point on the stave image and its
place on the photograph, and whether the stave is a grand staff.
"""
struct HomrStaveReading
	symbols::Vector{HomrToken}
	grandstaff::Bool
end

Base.show(io::IO, r::HomrStaveReading) = print(io, "HomrStaveReading(", r.grandstaff ? "a grand staff" : "a stave", ", ",
	length(r.symbols), " symbols)")

"""
	homr_read_stave(model::HomrTransformer, numbers::ONNXNetwork, image::HomrStaveImage, page::HomrPage) -> HomrStaveReading

The symbols of a stave image ([`homr_stave_image`](@ref)) as homr reads them (`parse_staff_image`): read by the
Transformer ([`read_stave`](@ref)); on a stave that is not a grand staff, only those of the upper stave or of no stave
kept (`parse_staff_tromr`), as the Transformer reads every image as a grand staff; the numbers of time signatures and
of multi-measure rests read by `numbers` ([`homr_read_numbers`](@ref)); each symbol placed on the photograph of `page`,
through the page ([`homr_to_page`](@ref), [`homr_to_photo`](@ref)).
"""
function homr_read_stave(model::HomrTransformer, numbers::ONNXNetwork, s::HomrStaveImage, page::HomrPage)
	raw = read_stave(model, s.image)
	s.stave.grandstaff || filter!(x -> !homr_is_lower(x.position), raw)
	symbols = map(raw) do x
		point = isnan(x.x) || isnan(x.y) ? nothing : (Float64(x.x), Float64(x.y))
		place = point === nothing || startswith(x.rhythm, "chord") ? nothing : homr_to_photo(page, homr_to_page(s.mapping, point))
		HomrToken(x.rhythm, x.pitch, x.lift, x.articulation, x.slur, x.position, point, place)
	end
	HomrStaveReading(homr_read_numbers(numbers, s.image, symbols, s.stave), s.stave.grandstaff)
end

"""
	homr_read_staves(model::HomrTransformer, numbers::ONNXNetwork, images, page::HomrPage) -> Vector{Vector{HomrStaveReading}}

Each stave image of each system of a page ([`homr_stave_images`](@ref)) read by homr ([`homr_read_stave`](@ref)).
"""
homr_read_staves(model::HomrTransformer, numbers::ONNXNetwork, images::Vector{Vector{HomrStaveImage}}, page::HomrPage) =
	[[homr_read_stave(model, numbers, s, page) for s in system] for system in images]
