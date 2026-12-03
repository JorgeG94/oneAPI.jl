# Kernels whose arguments don't fit in the device's argument space
#
# Level Zero passes kernel arguments by value, and Intel GPUs accept at most 2048 bytes of
# them (`maxArgumentsSize`); larger kernels fail to build with "Total size of kernel arguments
# exceeds limit". A kernel over the limit is instead compiled as an `IndirectArguments`
# trampoline that takes a single device buffer, loads the original arguments from it, and
# calls the kernel function with them. Before each launch, the arguments are written to that
# buffer by `store_words!` launches that carry them by value, in chunks that fit, so that the
# upload is ordered with the launch on the stream without waiting for the host.
#
# The buffer is kept per kernel and stream: as a stream executes in order, the next launch's
# upload doesn't overwrite it before the previous launch has read it.

# The argument space of Intel's GPUs. It is a constant rather than a query of the device,
# so that whether a kernel is indirect is known from its types, and `zefunction` is inferred.
const ARGUMENT_SPACE = 2048

# Bytes of the kernel's parameters, laid out like `call_arguments` passes them.
@generated function argument_bytes(::Type{F}, ::Type{TT}) where {F, TT}
    bytes = 0
    for T in (KernelState, F, TT.parameters...)
        (isghosttype(T) || Core.Compiler.isconstType(T)) && continue
        size, align = isbitstype(T) ? (sizeof(T), Base.datatype_alignment(T)) : (8, 8)
        bytes = cld(bytes, align) * align + size
    end
    return :($bytes)
end

@inline exceeds_argument_space(::Type{F}, ::Type{TT}) where {F, TT} =
    isbitstype(TT) && argument_bytes(F, TT) > ARGUMENT_SPACE

const ArgumentBuffer = oneDeviceArray{UInt64, 1, AS.CrossWorkgroup}

struct IndirectArguments{F, TT}
    f::F
end

function (kernel::IndirectArguments{F, TT})(buffer::ArgumentBuffer) where {F, TT}
    args = unsafe_load(reinterpret(LLVMPtr{TT, AS.CrossWorkgroup}, pointer(buffer)))
    kernel.f(args...)
    return
end

# words of the arguments each `store_words!` launch carries, leaving room in its argument
# space for the buffer, the offset and the kernel state
const WORDS_PER_STORE = 224

function store_words!(buffer, offset::Int, words::NTuple{N, UInt64}) where {N}
    i = get_global_id()
    if i <= N
        @inbounds buffer[offset + i] = words[i]
    end
    return
end

# the device buffer of a kernel on a stream, the words last written to it, and room to
# lay out the next arguments in
struct ArgumentBuffers
    device::oneVector{UInt64}
    uploaded::Vector{UInt64}
    next::Vector{UInt64}
end

const argument_buffers = Dict{Tuple{ZeKernel, Any}, ArgumentBuffers}()
const argument_buffers_lock = ReentrantLock()

# write `args` to the buffer of `fun` on `queue`, and return the buffer to pass to the
# trampoline. only the chunks that differ from the last upload are written.
function upload_arguments!(fun::ZeKernel, queue, args::TT) where {TT}
    nwords = cld(sizeof(TT), 8)
    padded = cld(nwords, WORDS_PER_STORE) * WORDS_PER_STORE
    @lock argument_buffers_lock begin
        first_upload = !haskey(argument_buffers, (fun, queue))
        buffers = get!(argument_buffers, (fun, queue)) do
            ArgumentBuffers(oneVector{UInt64}(undef, padded), Base.zeros(UInt64, padded), Base.zeros(UInt64, padded))
        end
        (; device, uploaded, next) = buffers
        GC.@preserve next unsafe_store!(Ptr{TT}(pointer(next)), args)
        for offset in 0:WORDS_PER_STORE:(nwords - 1)
            chunk = ntuple(i -> @inbounds(next[offset + i]), Val(WORDS_PER_STORE))
            if first_upload || chunk != ntuple(i -> @inbounds(uploaded[offset + i]), Val(WORDS_PER_STORE))
                @oneapi queue=queue items=WORDS_PER_STORE store_words!(device, offset, chunk)
                copyto!(uploaded, offset + 1, next, offset + 1, WORDS_PER_STORE)
            end
        end
        return kernel_convert(device)
    end
end
@inline function call(kernel::HostKernel{IndirectArguments{F, TT}}, args::Tuple;
                      queue=global_stream(context(), device()), call_kwargs...) where {F, TT}
    buffer = upload_arguments!(kernel.fun, queue, args::TT)
    return invoke(call, Tuple{AbstractKernel, Tuple}, kernel, (buffer,); queue, call_kwargs...)
end
