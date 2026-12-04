using System;
using UnityEngine;
namespace NeuralShadow.Capture
{
    [DefaultExecutionOrder(-1000)]
    public sealed class BackboneCaptureBinding : MonoBehaviour
    {
        public BackboneCaptureRendererFeature feature;
        public TextAsset modelContract;
        public ComputeShader backboneKernel;
        public void BindBackbone()
        {
            if(feature==null||modelContract==null||backboneKernel==null)
                throw new InvalidOperationException("Frozen V3 capture binding is incomplete");
            feature.contract=modelContract;
            feature.model=modelContract;
            feature.fusedNetwork=backboneKernel;
            // The training capture contract uses measured FP16 hidden storage.
            // The final UPM renderer continues to use its FP32 default.
            feature.halfPrecisionCompute=CaptureArguments.Arg("-captureFullPrecision")==null;
        }
        void Awake()=>BindBackbone();
    }
}
