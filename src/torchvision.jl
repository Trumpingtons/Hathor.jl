# torchvision's classifiers of images, ported from torchvision (torchvision/models/resnet.py, densenet.py and
# googlenet.py, 0.18), Copyright Soumith Chintala and the torchvision contributors, BSD 3-Clause License: ResNet with
# its bottleneck or basic blocks (He, Zhang, Ren and Sun, 2016), DenseNet (Huang, Liu, van der Maaten and Weinberger,
# 2017) and GoogLeNet (Szegedy et al., 2015), each built from a state dictionary PyTorch saved, by the names of its
# tensors, with whatever number of classes its last layer has. Arrays are (width, height, channels, batch), PyTorch's
# dimensions reversed.

"""The tensor `name` of a state dictionary as a Julia array: its values, its dimensions in the reverse of PyTorch's order."""
function torch_array(tensors::AbstractDict, name::AbstractString)
	haskey(tensors, name) || error("The state dictionary has no tensor $(name).")
	t = tensors[name]
	reshape(t.values, reverse(t.shape)...)
end

"""The batch normalisation `prefix` of a state dictionary, in inference, of ε `eps`."""
torch_norm(tensors::AbstractDict, prefix::AbstractString; eps::Real = 1f-5) =
	Seshat.BatchNorm(torch_array(tensors, "$(prefix).running_mean"), torch_array(tensors, "$(prefix).running_var"),
		torch_array(tensors, "$(prefix).weight"), torch_array(tensors, "$(prefix).bias"), Float32(eps))

"""
A convolution without bias of a state dictionary (`conv`), its batch normalisation (`norm`) and an activation: of
`stride`, padded on every side by half its kernel unless `pad` says otherwise.
"""
function torch_conv_norm(tensors::AbstractDict, conv::AbstractString, norm::AbstractString; stride::Int = 1,
		pad::Union{Nothing, Int} = nothing, activation::Symbol = :relu, eps::Real = 1f-5)
	weight = torch_array(tensors, "$(conv).weight")
	p = something(pad, (size(weight, 1) - 1) ÷ 2)
	Seshat.ConvNorm(weight, (stride, stride), (p, p, p, p), 1, torch_norm(tensors, norm; eps), activation)
end

"""
PyTorch's max pooling of `x` by windows of `k` at `stride`, padded by `pad` on every side (the padding never the
largest), its output's size rounded up with `ceil_mode`, a last window that starts in the padding left out.
"""
function torch_maxpool(x::Array{Float32, 4}, k::Int, stride::Int, pad::Int; ceil_mode::Bool = false)
	function out(n)
		o = (ceil_mode ? cld(n + 2pad - k, stride) : fld(n + 2pad - k, stride)) + 1
		ceil_mode && (o - 1) * stride >= n + pad ? o - 1 : o
	end
	w, h = size(x, 1), size(x, 2)
	ow, oh = out(w), out(h)
	padded = fill(-Inf32, max((ow - 1) * stride + k, w + 2pad), max((oh - 1) * stride + k, h + 2pad), size(x, 3), size(x, 4))
	padded[pad + 1:pad + w, pad + 1:pad + h, :, :] = x
	NNlib.maxpool(padded, (k, k); stride = (stride, stride))[1:ow, 1:oh, :, :]
end

"""The mean of each channel of each image of `x` over its places, as (channels, batch): PyTorch's adaptive average pooling to 1 by 1, flattened."""
torch_global_mean(x::Array{Float32, 4}) = dropdims(sum(x; dims = (1, 2)); dims = (1, 2)) ./ Float32(size(x, 1) * size(x, 2))

"""A block of a ResNet: two or three convolutions with their normalisations, and the shortcut added before the last ReLU, a convolution of 1 by 1 where the block changes the image's size."""
struct TorchResidualBlock
	convolutions::Vector{Seshat.ConvNorm}
	shortcut::Union{Nothing, Seshat.ConvNorm}
end

function (block::TorchResidualBlock)(x::Array{Float32, 4})
	y = x
	for c in block.convolutions
		y = c(y)
	end
	NNlib.relu.(y .+ (block.shortcut === nothing ? x : block.shortcut(x)))
end

"""
	TorchvisionResNet

torchvision's ResNet: a convolution of 7 by 7 of stride 2 and a max pooling, four stages of residual blocks (of three
convolutions, 1, 3 and 1 wide, in ResNet-50 and deeper; of two of 3 by 3 in ResNet-18 and 34), the first block of each
stage after the first of stride 2, then the mean of each channel and a linear layer.
"""
struct TorchvisionResNet
	stem::Seshat.ConvNorm
	blocks::Vector{TorchResidualBlock}
	weight::Matrix{Float32}
	bias::Vector{Float32}
end

"""The ResNet of torchvision's state dictionary `tensors`, its depth and blocks read from the names of its tensors."""
function TorchvisionResNet(tensors::AbstractDict)
	bottleneck = haskey(tensors, "layer1.0.conv3.weight")
	blocks = TorchResidualBlock[]
	for stage in 1:4
		for b in 0:typemax(Int)
			p = "layer$(stage).$(b)"
			haskey(tensors, "$(p).conv1.weight") || break
			stride = stage > 1 && b == 0 ? 2 : 1
			# torchvision's (version 1.5): the stride on the convolution of 3 by 3, the second of a bottleneck
			convolutions = bottleneck ?
				[torch_conv_norm(tensors, "$(p).conv1", "$(p).bn1"), torch_conv_norm(tensors, "$(p).conv2", "$(p).bn2"; stride),
					torch_conv_norm(tensors, "$(p).conv3", "$(p).bn3"; activation = :none)] :
				[torch_conv_norm(tensors, "$(p).conv1", "$(p).bn1"; stride), torch_conv_norm(tensors, "$(p).conv2", "$(p).bn2"; activation = :none)]
			shortcut = haskey(tensors, "$(p).downsample.0.weight") ?
				torch_conv_norm(tensors, "$(p).downsample.0", "$(p).downsample.1"; stride, pad = 0, activation = :none) : nothing
			push!(blocks, TorchResidualBlock(convolutions, shortcut))
		end
	end
	TorchvisionResNet(torch_conv_norm(tensors, "conv1", "bn1"; stride = 2), blocks, torch_array(tensors, "fc.weight") |> permutedims,
		torch_array(tensors, "fc.bias"))
end

function (network::TorchvisionResNet)(x::Array{Float32, 4})
	x = torch_maxpool(network.stem(x), 3, 2, 1)
	for block in network.blocks
		x = block(x)
	end
	network.weight * torch_global_mean(x) .+ network.bias
end

"""A layer of a DenseNet: normalisation, ReLU and a convolution of 1 by 1, then normalisation, ReLU and one of 3 by 3, its new channels put after its input's."""
struct TorchDenseLayer
	norm1::Seshat.BatchNorm
	conv1::Array{Float32, 4}
	norm2::Seshat.BatchNorm
	conv2::Array{Float32, 4}
end

"""A transition of a DenseNet: normalisation, ReLU, a convolution of 1 by 1 and an average pooling of 2 by 2."""
struct TorchTransition
	norm::Seshat.BatchNorm
	conv::Array{Float32, 4}
end

"""
	TorchvisionDenseNet

torchvision's DenseNet: a convolution of 7 by 7 of stride 2 with its normalisation and ReLU, a max pooling, dense
blocks with transitions between them, a last normalisation and ReLU, the mean of each channel and a linear layer.
"""
struct TorchvisionDenseNet
	stem::Seshat.ConvNorm
	blocks::Vector{Vector{TorchDenseLayer}}
	transitions::Vector{TorchTransition}
	norm::Seshat.BatchNorm
	weight::Matrix{Float32}
	bias::Vector{Float32}
end

"""The DenseNet of torchvision's state dictionary `tensors`, its blocks and layers read from the names of its tensors."""
function TorchvisionDenseNet(tensors::AbstractDict)
	blocks, transitions = Vector{TorchDenseLayer}[], TorchTransition[]
	for b in 1:typemax(Int)
		haskey(tensors, "features.denseblock$(b).denselayer1.conv1.weight") || break
		layers = TorchDenseLayer[]
		for l in 1:typemax(Int)
			p = "features.denseblock$(b).denselayer$(l)"
			haskey(tensors, "$(p).conv1.weight") || break
			push!(layers, TorchDenseLayer(torch_norm(tensors, "$(p).norm1"), torch_array(tensors, "$(p).conv1.weight"),
				torch_norm(tensors, "$(p).norm2"), torch_array(tensors, "$(p).conv2.weight")))
		end
		push!(blocks, layers)
		t = "features.transition$(b)"
		haskey(tensors, "$(t).conv.weight") && push!(transitions, TorchTransition(torch_norm(tensors, "$(t).norm"), torch_array(tensors, "$(t).conv.weight")))
	end
	norm = torch_norm(tensors, "features.norm$(length(blocks) + 1)")
	TorchvisionDenseNet(torch_conv_norm(tensors, "features.conv0", "features.norm0"; stride = 2), blocks, transitions, norm,
		permutedims(torch_array(tensors, "classifier.weight")), torch_array(tensors, "classifier.bias"))
end

function (network::TorchvisionDenseNet)(x::Array{Float32, 4})
	x = torch_maxpool(network.stem(x), 3, 2, 1)
	for (b, layers) in enumerate(network.blocks)
		for layer in layers
			y = Seshat.convolution(NNlib.relu.(layer.norm1(x)), layer.conv1)
			y = Seshat.convolution(NNlib.relu.(layer.norm2(y)), layer.conv2; pad = 1)
			x = cat(x, y; dims = 3)
		end
		if b <= length(network.transitions)
			t = network.transitions[b]
			x = NNlib.meanpool(Seshat.convolution(NNlib.relu.(t.norm(x)), t.conv), (2, 2))
		end
	end
	network.weight * torch_global_mean(NNlib.relu.(network.norm(x))) .+ network.bias
end

"""
An inception module of GoogLeNet: a convolution of 1 by 1; one of 1 by 1 then one of 3 by 3; another such pair
(torchvision's, where the paper has 5 by 5); a max pooling of 3 by 3 then a convolution of 1 by 1; their channels put
one after the other.
"""
struct TorchInception
	branch1::Seshat.ConvNorm
	branch2::Vector{Seshat.ConvNorm}
	branch3::Vector{Seshat.ConvNorm}
	branch4::Seshat.ConvNorm
end

function (m::TorchInception)(x::Array{Float32, 4})
	b2 = m.branch2[2](m.branch2[1](x))
	b3 = m.branch3[2](m.branch3[1](x))
	b4 = m.branch4(torch_maxpool(x, 3, 1, 1; ceil_mode = true))
	cat(m.branch1(x), b2, b3, b4; dims = 3)
end

"""
	TorchvisionGoogLeNet

torchvision's GoogLeNet without its auxiliary classifiers: three convolutions with max poolings, nine inception
modules with max poolings after the second and the seventh, the mean of each channel and a linear layer; its
convolutions normalised with ε = 0.001. With `transform_input`, as torchvision sets it for the weights trained on
ImageNet, the image normalised by ImageNet's means and deviations is normalised again to a mean of 0.5 and a deviation
of 0.5 for each channel.
"""
struct TorchvisionGoogLeNet
	stem::Vector{Seshat.ConvNorm}
	inceptions::Vector{TorchInception}
	weight::Matrix{Float32}
	bias::Vector{Float32}
	transform_input::Bool
end

"""The GoogLeNet of torchvision's state dictionary `tensors`; `transform_input` as torchvision's `googlenet(pretrained = true)` sets it."""
function TorchvisionGoogLeNet(tensors::AbstractDict; transform_input::Bool = true)
	basic(p; stride = 1) = torch_conv_norm(tensors, "$(p).conv", "$(p).bn"; stride, eps = 1f-3)
	inceptions = [TorchInception(basic("inception$(n).branch1"), [basic("inception$(n).branch2.0"), basic("inception$(n).branch2.1")],
		[basic("inception$(n).branch3.0"), basic("inception$(n).branch3.1")], basic("inception$(n).branch4.1"))
		for n in ("3a", "3b", "4a", "4b", "4c", "4d", "4e", "5a", "5b")]
	TorchvisionGoogLeNet([basic("conv1"; stride = 2), basic("conv2"), basic("conv3")], inceptions,
		permutedims(torch_array(tensors, "fc.weight")), torch_array(tensors, "fc.bias"), transform_input)
end

function (network::TorchvisionGoogLeNet)(x::Array{Float32, 4})
	if network.transform_input
		# torchvision's _transform_input: from ImageNet's normalisation to (x - 0.5) / 0.5
		mean, std = Float32[0.485, 0.456, 0.406], Float32[0.229, 0.224, 0.225]
		x = x .* reshape(std ./ 0.5f0, 1, 1, 3) .+ reshape((mean .- 0.5f0) ./ 0.5f0, 1, 1, 3)
	end
	x = torch_maxpool(network.stem[1](x), 3, 2, 0; ceil_mode = true)
	x = torch_maxpool(network.stem[3](network.stem[2](x)), 3, 2, 0; ceil_mode = true)
	for (i, m) in enumerate(network.inceptions)
		x = m(x)
		i == 2 && (x = torch_maxpool(x, 3, 2, 0; ceil_mode = true))
		i == 7 && (x = torch_maxpool(x, 2, 2, 0; ceil_mode = true))
	end
	network.weight * torch_global_mean(x) .+ network.bias
end
