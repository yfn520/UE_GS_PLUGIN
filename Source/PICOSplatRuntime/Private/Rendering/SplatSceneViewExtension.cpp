/*
  Copyright (c) 2025 PICO Technology Co., Ltd. See LICENSE.md.
*/

#include "SplatSceneViewExtension.h"

#include "Logging.h"
#include "PostProcess/PostProcessing.h"
#include "SplatRendering.h"
#include "SplatRenderingUtilities.h"
#include "SplatSettings.h"
#include "StereoRendering.h"

namespace PICO::Splat
{
namespace
{
/**
 * See comment in SplatRendering.cpp.
 */
BEGIN_SHADER_PARAMETER_STRUCT(FCPUSortRenderProducerParameters, )
SHADER_PARAMETER_RDG_BUFFER_UAV(RWBuffer<uint2>, IndicesUAV)
END_SHADER_PARAMETER_STRUCT()

Shaders::FRenderSplatSharedParameters
SetSharedParameters(const FSceneView& View, FSplatSceneProxy* Proxy)
{
	check(Proxy);

	Shaders::FRenderSplatSharedParameters Params;
	Params.View = View.ViewUniformBuffer;
	Params.InstancedView = View.GetInstancedViewUniformBuffer();
	Params.local_to_world = FMatrix44f(Proxy->GetLocalToWorld());
	Params.Positions = MakePositionParams(Proxy);
	Params.transforms = Proxy->GetTransformsSRV();
	Params.colors = Proxy->GetColorsSRV();
	Params.rots = Proxy->GetRotsSRV();
	Params.scales = Proxy->GetScalesSRV();
	Params.two_focal_length = 2 * GetFocalLength(View);
	
	FMatrix44f l2v = FMatrix44f(Proxy->GetLocalToWorld() * View.ViewMatrices.GetViewMatrix());
	Params.local_to_view =
		FMatrix44f(l2v);
	Params.world_to_clip_cpu = FMatrix44f(Proxy->GetLocalToWorld() * GetViewProj(View));
	Params.view_proj = FMatrix44f(GetViewProj(View));
	//Params.num_splats = 
	return Params;
}
} // namespace

FSplatSceneViewExtension::FSplatSceneViewExtension(
	const FAutoRegister& AutoRegister)
	: FSceneViewExtensionBase(AutoRegister)
	, bIsSortingOnGPU(USplatSettings::IsSortingOnGPU())
	, Proxies()
{
	FSceneViewExtensionIsActiveFunctor IsActiveFunctor;
	IsActiveFunctor.IsActiveFunction =
		[](const ISceneViewExtension* SceneViewExtension,
	       const FSceneViewExtensionContext& Context)
	{
		check(SceneViewExtension);
		const FSplatSceneViewExtension* SplatSceneViewExtension =
			static_cast<const FSplatSceneViewExtension*>(SceneViewExtension);

		return TOptional<bool>(SplatSceneViewExtension->Proxies.Num() > 0);
	};

	IsActiveThisFrameFunctions.Add(IsActiveFunctor);
	
	BufferCreated = false;
	SplatInstanceSize = 128;

	// 只投递一次，在渲染线程创建 buffer
	ENQUEUE_RENDER_COMMAND(BuildSplatMeshBuffers)(
		[this](FRHICommandListImmediate& RHICmdList)
		{
			BuildSplatMeshBuffers_RenderThread(RHICmdList);
		});
}

void FSplatSceneViewExtension::BuildSplatMeshBuffers_RenderThread(
    FRHICommandListImmediate& RHICmdList)
{
    check(IsInRenderingThread());

    TArray<FVector3f> Positions;
    TArray<uint32> Indices;
    Positions.SetNum(4 * SplatInstanceSize);
    Indices.SetNum(6 * SplatInstanceSize);

    for (uint32 i = 0; i < SplatInstanceSize; ++i)
    {
        float SubIndexAsFloat = *reinterpret_cast<float*>(&i);
        Positions[i*4 + 0] = FVector3f(-1, -1, SubIndexAsFloat);
        Positions[i*4 + 1] = FVector3f( 1, -1, SubIndexAsFloat);
        Positions[i*4 + 2] = FVector3f(-1,  1, SubIndexAsFloat);
        Positions[i*4 + 3] = FVector3f( 1,  1, SubIndexAsFloat);

        uint32 b = i * 4;
        Indices[i*6 + 0] = b + 0; Indices[i*6 + 1] = b + 1; Indices[i*6 + 2] = b + 2;
        Indices[i*6 + 3] = b + 1; Indices[i*6 + 4] = b + 3; Indices[i*6 + 5] = b + 2;
    }

    // ---- Vertex Buffer (UE5.3 API) ----
    {
        FRHIResourceCreateInfo CreateInfo(TEXT("SplatVertexBuffer"));
        OutVertexBuffer = RHICmdList.CreateVertexBuffer(
            Positions.Num() * sizeof(FVector3f),
            BUF_Static | BUF_VertexBuffer,
            CreateInfo);

        void* Data = RHICmdList.LockBuffer(
            OutVertexBuffer, 0,
            Positions.Num() * sizeof(FVector3f),
            RLM_WriteOnly);
        FMemory::Memcpy(Data, Positions.GetData(),
            Positions.Num() * sizeof(FVector3f));
        RHICmdList.UnlockBuffer(OutVertexBuffer);
    }

    // ---- Index Buffer (UE5.3 API) ----
    {
        FRHIResourceCreateInfo CreateInfo(TEXT("SplatIndexBuffer"));
        OutIndexBuffer = RHICmdList.CreateIndexBuffer(
            sizeof(uint32),
            Indices.Num() * sizeof(uint32),
            BUF_Static | BUF_IndexBuffer,
            CreateInfo);

        void* Data = RHICmdList.LockBuffer(
            OutIndexBuffer, 0,
            Indices.Num() * sizeof(uint32),
            RLM_WriteOnly);
        FMemory::Memcpy(Data, Indices.GetData(),
            Indices.Num() * sizeof(uint32));
        RHICmdList.UnlockBuffer(OutIndexBuffer);
    }
}

void FSplatSceneViewExtension::PreRenderView_RenderThread(
	FRDGBuilder& GraphBuilder, FSceneView& View)
{
	/**
	 * Full & primary passes do actual splat calculations, which are shared with
	 * secondary passes (if applicable).
	 *
	 * Full pass: Non-stereo.
	 * Primary: First eye, or both (e.g. instanced stereo or multiview).
	 * Secondary: Second eye.
	 */
	if (IStereoRendering::IsASecondaryView(View))
	{
		return;
	}
	
	for (auto& Proxy : Proxies)
	{
		check(Proxy);

		if (!Proxy->IsVisible(View))
		{
			continue;
		}

		uint32 NumSplats = Proxy->GetNumSplats();

		FRDGPassRef ProjPass = ComputeTransforms(GraphBuilder, View, Proxy);
		
		if (bIsSortingOnGPU)
		{
			FRDGBufferDesc IndexDesc =
				FRDGBufferDesc::CreateBufferDesc(sizeof(uint32), NumSplats);
			Proxy->GetIndicesFake() =
				GraphBuilder.CreateBuffer(IndexDesc, TEXT("Indices"));

			FRDGBufferDesc DistanceDesc =
				FRDGBufferDesc::CreateBufferDesc(sizeof(uint16), NumSplats);
			Proxy->GetDistancesFake() =
				GraphBuilder.CreateBuffer(DistanceDesc, TEXT("Distances"));

			FRDGPassRef DistPass = CalculateDistances(
				GraphBuilder,
				View,
				Proxy,
				Proxy->GetIndicesFake(),
				Proxy->GetDistancesFake());

			FRDGPassRef SortPass = SortSplats(
				GraphBuilder,
				View,
				Proxy,
				Proxy->GetIndicesFake(),
				Proxy->GetDistancesFake());
		}
		else
		{
			FRDGBufferDesc IndexDesc =
				FRDGBufferDesc::CreateBufferDesc(sizeof(uint32), NumSplats);
			Proxy->GetIndicesFake() = GraphBuilder.CreateBuffer(
				IndexDesc, TEXT("IndicesWithDistances"));

			Proxy->TryEnqueueSort(GetOrigin(View), GetForward(View));
		}
	}
}

void FSplatSceneViewExtension::PrePostProcessPass_RenderThread(
	FRDGBuilder& GraphBuilder,
	const FSceneView& View,
	const FPostProcessingInputs& Inputs)
{
	for (auto& Proxy : Proxies)
	{
		check(Proxy);

		if (!Proxy->IsVisible(View))
		{
			continue;
		}
		if (Proxy->NeedsSort())
		{
			continue;
		}

		if (!bIsSortingOnGPU)
		{
			FCPUSortRenderProducerParameters* SetupParameters =
				GraphBuilder
					.AllocParameters<FCPUSortRenderProducerParameters>();
			SetupParameters->IndicesUAV =
				GraphBuilder.CreateUAV(Proxy->GetIndicesFake(), PF_R32G32_UINT);

			GraphBuilder.AddPass(
				RDG_EVENT_NAME("Splat: RDG Producer"),
				SetupParameters,
				ERDGPassFlags::Compute,
				[](FRHIComputeCommandList& RHICmdList) {});
		}

		Shaders::FRenderSplatSharedParameters Shared =
			SetSharedParameters(View, Proxy);
		Shared.num_splats = Proxy->GetNumSplats();
		
		Shaders::FRenderSplatPS::FParameters ParamsPS;
		check(Inputs.SceneTextures);
		ParamsPS.RenderTargets[0] = FRenderTargetBinding(
			(*Inputs.SceneTextures)->SceneColorTexture,
			ERenderTargetLoadAction::ELoad);
		ParamsPS.RenderTargets.DepthStencil = FDepthStencilBinding(
			(*Inputs.SceneTextures)->SceneDepthTexture,
			ERenderTargetLoadAction::ELoad,
			FExclusiveDepthStencil::DepthWrite_StencilNop);

		if (bIsSortingOnGPU)
		{
			FRenderSplatGPUSortDeps* PassParameters =
				GraphBuilder.AllocParameters<FRenderSplatGPUSortDeps>();

			PassParameters->Indices =
				GraphBuilder.CreateSRV(Proxy->GetIndicesFake(), PF_R32_UINT);
			PassParameters->VS.Shared = Shared;
			PassParameters->VS.Indices = Proxy->GetIndicesSRV();
			PassParameters->PS = ParamsPS;

			GraphBuilder.AddPass(
				RDG_EVENT_NAME("Splat: Render %s", *Proxy->GetName()),
				PassParameters,
				ERDGPassFlags::Raster,
				[this, PassParameters, Proxy, &View](
					FRHICommandList& RHICmdList)
				{
					RenderSplatGPUSort(
						RHICmdList,
						PassParameters,
						Proxy->GetNumSplats(),
						View);
				});
		}
		else
		{
			FRenderSplatCPUSortDeps* PassParameters =
				GraphBuilder.AllocParameters<FRenderSplatCPUSortDeps>();

			PassParameters->Indices =
				GraphBuilder.CreateSRV(Proxy->GetIndicesFake(), PF_R32G32_UINT);
			PassParameters->VS.Shared = Shared;
			PassParameters->VS.Indices =
				Proxy->GetIndicesSRV(); // (Index, Distance).
			PassParameters->PS = ParamsPS;

			GraphBuilder.AddPass(
				RDG_EVENT_NAME("Splat: Render %s", *Proxy->GetName()),
				PassParameters,
				ERDGPassFlags::Raster,
				[this, PassParameters, Proxy, &View](
					FRHICommandList& RHICmdList)
				{
					RenderSplatCPUSort(
						RHICmdList,
						PassParameters,
						Proxy->GetNumSplats(),
						View, OutVertexBuffer, OutIndexBuffer,SplatInstanceSize);
				});
		}
	}
}

void FSplatSceneViewExtension::PostRenderBasePassMobile_RenderThread(
	FRHICommandList& RHICmdList, FSceneView& InView)
{
	for (auto& Proxy : Proxies)
	{
		check(Proxy);

		if (!Proxy->IsVisible(InView))
		{
			continue;
		}
		if (Proxy->NeedsSort())
		{
			continue;
		}

		Shaders::FRenderSplatSharedParameters Shared =
			SetSharedParameters(InView, Proxy);

		SCOPED_DRAW_EVENTF(
			RHICmdList,
			RenderSplat,
			TEXT("Splat: Render %s"),
			*Proxy->GetName());
		if (bIsSortingOnGPU)
		{
			FRenderSplatGPUSortDeps Parameters{};
			Parameters.VS.Shared = Shared;
			Parameters.VS.Indices = Proxy->GetIndicesSRV();
			RenderSplatGPUSort(
				RHICmdList, &Parameters, Proxy->GetNumSplats(), InView);
		}
		else
		{
			FRenderSplatCPUSortDeps Parameters{};
			Parameters.VS.Shared = Shared;
			Parameters.VS.Indices = Proxy->GetIndicesSRV();
			RenderSplatCPUSort(
			RHICmdList, &Parameters, Proxy->GetNumSplats(), InView, OutVertexBuffer,
OutIndexBuffer, SplatInstanceSize);
		}
	}
}

} // namespace PICO::Splat