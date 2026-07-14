using System;
using System.IO;
using System.Net.Sockets;
using System.Threading;
using UnityEngine;

// Richiede JsonUtility e blend shape EyeLookLeft/Right, JawOpen nel modello.
public class AvatarBridge : MonoBehaviour
{
    [SerializeField] private SkinnedMeshRenderer face;
    private TcpClient client;
    private StreamReader reader;
    private float gazeX, gazeY, mouth;

    [Serializable] private class Command { public string kind; public Payload payload; }
    [Serializable] private class Payload {
        public float x, y, openness; public string state, emotion, text, alias;
    }

    void Start()
    {
        client = new TcpClient("127.0.0.1", 8765);
        reader = new StreamReader(client.GetStream());
        new Thread(ReadLoop) { IsBackground = true }.Start();
    }

    void ReadLoop()
    {
        string line;
        while ((line = reader.ReadLine()) != null)
        {
            var command = JsonUtility.FromJson<Command>(line);
            if (command.kind == "gaze") { gazeX = command.payload.x; gazeY = command.payload.y; }
            if (command.kind == "viseme") mouth = command.payload.openness;
            // Collegare state/emotion a Animator parameters nel prefab di produzione.
        }
    }

    void Update()
    {
        transform.localRotation = Quaternion.Euler(-gazeY * 10f, gazeX * 18f, 0);
        if (face != null) face.SetBlendShapeWeight(0, mouth * 100f);
    }

    void OnApplicationQuit() { reader?.Close(); client?.Close(); }
}
