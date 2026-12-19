# A whole lead sheet read as the authors of Jazzmus read a page (github.com/JuanCarlosMartinezSevilla/ISMIR-Jazzmus, at
# the commit 643b49c: predict.py), Copyright Juan Carlos Martinez-Sevilla, MIT License: its staves found by the YOLO
# detector its authors published (src/yolo.jl, AGPL-3.0, which this file only calls), then each read by Jazzmus.

"""
	read_lead_sheet(model, detector, image) -> (staves, readings, text)

A whole lead sheet in `image` (a path, or Seshat's bytes of an image) read as the authors of Jazzmus read a page
(`predict.py`): its staves found by `detector` (the boxes of the class `staff` that [`detect_regions`](@ref) finds,
with its defaults), their corners cut to whole pixels and the staves ordered from the top of the page; each cut out
of the image and read by `model` ([`read_score`](@ref)); `text` the readings joined by a line `!!linebreak`. For
Jazzmus, `model = load_smt(:jazzmus)` and `detector = load_yolo(joinpath(download_smt(:jazzmus),
"yolo_staff_detector.pt"))`. `staves` are the boxes in the order read, `readings` the text of each.
"""
read_lead_sheet(model::SMTModel, detector::YOLODetector, path::AbstractString) = read_lead_sheet(model, detector, read_image(path))

function read_lead_sheet(model::SMTModel, detector::YOLODetector, image::AbstractArray{UInt8, 3})
	staves = filter(b -> lowercase(b.class) == "staff", detect_regions(detector, image))
	corners(b) = (trunc(Int, b.left), trunc(Int, b.top), trunc(Int, b.right), trunc(Int, b.bottom))
	# ordered by the top of each box, as cut to whole pixels; a box with no pixel left out
	staves = filter(b -> (c = corners(b); c[3] > c[1] && c[4] > c[2]), staves)
	sort!(staves; by = b -> corners(b)[2])
	readings = map(staves) do b
		x1, y1, x2, y2 = corners(b)
		last(read_score(model, image[:, x1 + 1:x2, y1 + 1:y2]))
	end
	staves, readings, join(readings, "!!linebreak\n")
end
