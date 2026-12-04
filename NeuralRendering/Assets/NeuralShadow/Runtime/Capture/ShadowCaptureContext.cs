using UnityEngine;
namespace NeuralShadow.Capture
{
    public sealed class ShadowCaptureContext : MonoBehaviour
    {
        public Light sun;
        public Material receiverMaterial, casterMaterial;
    }
}
