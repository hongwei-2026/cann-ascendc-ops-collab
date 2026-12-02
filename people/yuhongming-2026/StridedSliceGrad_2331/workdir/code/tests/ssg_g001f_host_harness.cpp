// Compile actual Host sources against an API with no input-data access methods.
#include <iostream>
#include <stdexcept>
#include "strided_slice_grad_tiling.cpp"
#include "strided_slice_grad_infershape.cpp"

void Require(bool condition) { if (!condition) throw std::runtime_error("Host metadata assertion failed"); }

gert::TilingContext Public(StridedSliceGradTilingData& data, ge::DataType index, ge::DataType value)
{
    gert::TilingContext context;
    context.data=&data;
    for (int i=0; i<4; ++i) { context.inputs[i].shape={4}; context.descs[i].type=index; }
    context.inputs[4].shape={2,3,5,6}; context.descs[4].type=value;
    context.output.shape={2,4,5,6};
    context.attrs.values[0]=3; context.attrs.values[4]=8;
    return context;
}

int main()
{
    try {
        int checked=0;
        for (auto index : {ge::DT_INT32,ge::DT_INT64}) for (auto value : {ge::DT_FLOAT16,ge::DT_FLOAT,ge::DT_BF16}) {
            StridedSliceGradTilingData data;
            auto context=Public(data,index,value);
            Require(optiling::StridedSliceGradTilingFunc(&context)==ge::GRAPH_SUCCESS);
            Require(data.rank==4 && data.totalY==240 && data.totalDy==180 && data.numSpecs==4);
            Require(data.indexBytes==(index==ge::DT_INT64 ? 8:4) && data.beginMask==3 && data.shrinkAxisMask==8);
            Require(context.key==(value==ge::DT_FLOAT16 ? 0:value==ge::DT_FLOAT ? 1:2) && context.block==1);
            Require(context.workspace[0]==16*1024*1024 && context.raw.size==sizeof(data));
            ++checked;
        }
        StridedSliceGradTilingData data;
        auto context=Public(data,ge::DT_INT32,ge::DT_FLOAT);
        for (int i=0; i<4; ++i) context.inputs[i].shape={0};
        context.output.shape={}; context.inputs[4].shape={};
        Require(optiling::StridedSliceGradTilingFunc(&context)==0 && data.totalY==1 && data.totalDy==1); ++checked;
        context=Public(data,ge::DT_INT64,ge::DT_BF16);
        context.output.shape={2,0,5,6}; context.inputs[4].shape={2,0,5,6};
        Require(optiling::StridedSliceGradTilingFunc(&context)==0 && data.totalY==0 && data.totalDy==0); ++checked;
        context.inputs[2].shape={3};
        Require(optiling::StridedSliceGradTilingFunc(&context)!=0); ++checked;
        context=Public(data,ge::DT_INT32,ge::DT_FLOAT); context.output.shape={2,-1,5,6};
        Require(optiling::StridedSliceGradTilingFunc(&context)!=0); ++checked;
        context.output.shape={1LL<<40,1LL<<40,1,1};
        Require(optiling::StridedSliceGradTilingFunc(&context)!=0); ++checked;
        gert::InferShapeContext infer;
        infer.input={4}; infer.output={2,4,5,6};
        Require(ops::InferShapeStridedSliceGrad(&infer)==0); ++checked;
        infer.output={2,-1,5,6}; Require(ops::InferShapeStridedSliceGrad(&infer)!=0); ++checked;
        infer.input={0}; infer.output={}; Require(ops::InferShapeStridedSliceGrad(&infer)==0); ++checked;
        infer.input={2}; Require(ops::InferShapeStridedSliceGrad(&infer)!=0); ++checked;
        std::cout << "HOST_METADATA_CHECKS=" << checked << " NO_INPUT_DATA_API" << std::endl;
    } catch (const std::exception& error) { std::cerr<<error.what()<<std::endl; return 1; }
}
