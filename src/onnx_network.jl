# A small network of an ONNX file run in Julia with NNlib: a graph of convolutions, ReLUs, max-poolings, flattening,
# concatenation, fully connected layers (Gemm) and reshapes, the layers small image classifiers are exported from
# PyTorch with. The arrays are laid out as Julia lays them out, their dimensions in the reverse order of the file's: a
# batch of images is (width, height, channels, batch) and a batch of vectors (features, batch).

"""
A network of an ONNX file, run step by step as its graph orders its nodes: each step the inputs it reads (by name),
the value it writes and what it does to them. `inputs` are the graph's inputs, `outputs` the values no step reads.
"""
struct ONNXNetwork
	inputs::Vector{String}
	steps::Vector{Tuple{Vector{String}, String, Function}}
	outputs::Vector{String}
end

Base.show(io::IO, n::ONNXNetwork) = print(io, "ONNXNetwork(", length(n.steps), " steps, inputs ", join(n.inputs, ", "),
	", outputs ", join(n.outputs, ", "), ")")

"""A whole-number attribute of a node, `default` when the node does not give it."""
onnx_attribute(node, name::AbstractString, default) = get(node.ints, name, default)

"""
	ONNXNetwork(path) -> ONNXNetwork

The network of the ONNX file `path`, read for Julia: its convolutions (of one group, without dilation, the same
padding on every side), ReLUs, max-poolings (without padding), flattenings at the first axis, concatenations, fully
connected layers (Gemm, A not transposed, its factors taken as 1) and reshapes by a constant shape. A node of another
kind is an error.
"""
function ONNXNetwork(path::AbstractString)
	graph = Seshat.read_onnx(path)
	tensors = onnx_tensors(path)
	weight(name) = Array{Float32}(tensors[name])
	constants = Dict{String, Vector{Int}}()
	steps = Tuple{Vector{String}, String, Function}[]
	unsupported(node, what) = error("$(path): the $(node.op) node $(node.name) $(what), which ONNXNetwork does not run.")
	for node in graph.nodes
		inputs, output = node.inputs, node.outputs[1]
		if node.op == "Constant"
			constants[output] = round.(Int, vec(node.value))
		elseif node.op == "Conv"
			onnx_attribute(node, "group", [1]) == [1] || unsupported(node, "has groups")
			all(==(1), onnx_attribute(node, "dilations", [1])) || unsupported(node, "is dilated")
			pads = onnx_attribute(node, "pads", [0])
			allequal(pads) || unsupported(node, "pads its sides unequally")
			w = weight(inputs[2])
			b = length(inputs) > 2 ? vec(weight(inputs[3])) : zeros(Float32, size(w, 4))
			stride = Tuple(reverse(onnx_attribute(node, "strides", [1, 1])))
			push!(steps, (inputs[1:1], output, x -> NNlib.conv(x[1], w; stride, pad = pads[1], flipped = true) .+ reshape(b, 1, 1, :, 1)))
		elseif node.op == "Relu"
			push!(steps, (inputs, output, x -> NNlib.relu.(x[1])))
		elseif node.op == "MaxPool"
			all(==(0), onnx_attribute(node, "pads", [0])) || unsupported(node, "is padded")
			onnx_attribute(node, "ceil_mode", [0]) == [0] || unsupported(node, "rounds up")
			kernel = Tuple(reverse(node.ints["kernel_shape"]))
			stride = Tuple(reverse(onnx_attribute(node, "strides", collect(kernel))))
			push!(steps, (inputs, output, x -> NNlib.maxpool(x[1], kernel; stride)))
		elseif node.op == "Flatten"
			onnx_attribute(node, "axis", [1]) == [1] || unsupported(node, "flattens at another axis than the first")
			push!(steps, (inputs, output, x -> reshape(x[1], :, size(x[1], ndims(x[1])))))
		elseif node.op == "Concat"
			axis = node.ints["axis"][1]
			push!(steps, (inputs, output, x -> cat(x...; dims = axis < 0 ? -axis : ndims(x[1]) - axis)))
		elseif node.op == "Gemm"
			onnx_attribute(node, "transA", [0]) == [0] || unsupported(node, "transposes A")
			# ONNX's B as Julia lays it out: (inputs, outputs) when transB, (outputs, inputs) otherwise
			w = onnx_attribute(node, "transB", [0]) == [1] ? permutedims(weight(inputs[2])) : weight(inputs[2])
			b = length(inputs) > 2 ? vec(weight(inputs[3])) : zeros(Float32, size(w, 1))
			push!(steps, (inputs[1:1], output, x -> w * x[1] .+ b))
		elseif node.op == "Reshape"
			haskey(constants, inputs[2]) || unsupported(node, "takes a shape that is not a constant")
			shape = constants[inputs[2]]
			push!(steps, (inputs[1:1], output, x -> onnx_reshape(x[1], shape)))
		else
			unsupported(node, "is of a kind")
		end
	end
	consumed = Set(i for (inputs, _, _) in steps for i in inputs)
	ONNXNetwork(first.(graph.inputs), steps, [o for (_, o, _) in steps if !(o in consumed)])
end

"""
`x` reshaped to the ONNX shape `shape` (in the file's order): -1 for the dimension left over, 0 for the dimension `x`
has there.
"""
function onnx_reshape(x::AbstractArray, shape::Vector{Int})
	rank = ndims(x)
	dims = map(reverse(collect(enumerate(shape)))) do (i, d)
		d == -1 ? Colon() : d == 0 ? size(x, rank - i + 1) : d
	end
	reshape(x, dims...)
end

"""
	(network::ONNXNetwork)(inputs::Pair...) -> Dict{String, Array{Float32}}

The outputs of the network, by name, for its inputs given by name (`"crop" => crops`), each laid out as Julia lays
out an array.
"""
function (n::ONNXNetwork)(inputs::Pair{<:AbstractString}...)
	values = Dict{String, Array{Float32}}(String(k) => v for (k, v) in inputs)
	for name in n.inputs
		haskey(values, name) || throw(ArgumentError("the network has an input $(name), which is not given"))
	end
	for (names, output, step) in n.steps
		values[output] = step([values[i] for i in names])
	end
	Dict(o => values[o] for o in n.outputs)
end
