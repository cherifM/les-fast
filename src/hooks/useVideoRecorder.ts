import { useCallback, useRef, useState } from 'react';

/** WebM screen recording via canvas.captureStream + MediaRecorder. */
export function useVideoRecorder(getStepCount: () => number) {
  const [recording, setRecording] = useState(false);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);

  const toggle = useCallback(
    (canvas: HTMLCanvasElement | null) => {
      if (recorderRef.current) {
        recorderRef.current.stop();
        return;
      }
      if (!canvas || !('captureStream' in canvas) || typeof MediaRecorder === 'undefined') return;
      try {
        const mime = ['video/webm;codecs=vp9', 'video/webm'].find((m) =>
          MediaRecorder.isTypeSupported(m),
        );
        const rec = new MediaRecorder(
          canvas.captureStream(30),
          mime ? { mimeType: mime } : undefined,
        );
        chunksRef.current = [];
        rec.ondataavailable = (e) => {
          if (e.data.size) chunksRef.current.push(e.data);
        };
        rec.onstop = () => {
          const blob = new Blob(chunksRef.current, { type: 'video/webm' });
          const url = URL.createObjectURL(blob);
          const a = document.createElement('a');
          a.href = url;
          a.download = `les_sim_t${getStepCount()}.webm`;
          a.click();
          setTimeout(() => URL.revokeObjectURL(url), 1000);
          recorderRef.current = null;
          setRecording(false);
        };
        recorderRef.current = rec;
        rec.start(200);
        setRecording(true);
      } catch {
        recorderRef.current = null;
        setRecording(false);
      }
    },
    [getStepCount],
  );

  return { recording, toggle };
}
