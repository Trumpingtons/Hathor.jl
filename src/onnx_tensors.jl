# The tensors of an ONNX file in their own types: the floats, and the integers of 8, 32 and 64 bits that a model
# quantised by ONNX Runtime keeps its weights in, which Seshat's `read_onnx` leaves out (it reads numbers as Float32).
# Read with Seshat's protobuf reader; the nodes are Seshat's `read_onnx`'s.

# ONNX's numbers of fields: ModelProto.graph 7; GraphProto.initializer 5; TensorProto.dims 1, .data_type 2,
# .float_data 4, .int32_data 5, .int64_data 7, .name 8, .raw_data 9, .data_location 14; and its data types
const ONNX_ELEMENT_TYPES = Dict(1 => Float32, 2 => UInt8, 3 => Int8, 6 => Int32, 7 => Int64, 11 => Float64)

"""
The numbers of the tensor `tensor` (a TensorProto) in their own type, laid out as Julia lays out an array (its
dimensions in the reverse order of the file's), or `nothing` for one of a type Hathor does not read or held outside
the file.
"""
function onnx_typed_tensor(tensor::Seshat.Bytes)
	Seshat.integer(tensor, 14) == 1 && return nothing
	T = get(ONNX_ELEMENT_TYPES, Seshat.integer(tensor, 2), nothing)
	T === nothing && return nothing
	dims = Tuple(reverse(Seshat.integers(tensor, 1)))
	raw = Seshat.message(tensor, 9)
	values = if raw !== nothing
		ltoh.(reinterpret(T, copy(raw)))
	elseif T == Float32
		Seshat.floats(tensor, 4)
	elseif T == Int64
		Int64.(Seshat.integers(tensor, 7))
	else
		# int32_data holds the integers of 8 and 32 bits, each as an int32
		T.(Seshat.integers(tensor, 5))
	end
	length(values) == prod(dims; init = 1) || error("A tensor of the ONNX file has $(length(values)) numbers for the dimensions $(reverse(dims)).")
	reshape(collect(values), dims)
end

"""
	onnx_tensors(path) -> Dict{String, Array}

The tensors held in the ONNX file at `path`, by their names in the file, each in its own type (Float32, UInt8, Int8,
Int32, Int64 or Float64) and laid out as Julia lays out an array: a tensor of dimensions (a, b) in the file is (b, a)
here.
"""
function onnx_tensors(path::AbstractString)
	bytes = read(path)
	graph = Seshat.message(view(bytes, 1:length(bytes)), 7)
	graph === nothing && error("$(path) has no graph: it is not an ONNX model.")
	tensors = Dict{String, Array}()
	for t in Seshat.messages(graph, 5)
		values = onnx_typed_tensor(t)
		values === nothing || (tensors[Seshat.text(t, 8)] = values)
	end
	tensors
end
