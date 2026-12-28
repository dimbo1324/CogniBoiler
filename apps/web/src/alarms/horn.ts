// The audible alarm: a short two-tone beep every two seconds while an unacknowledged critical
// alarm stands and the operator has not silenced it. Generated with Web Audio, so there is
// no sound file to ship. Browsers only allow sound after a user gesture; signing in is one.

const PERIOD_MS = 2000;
/** Gain at full volume: loud enough across a room, short of distorting a laptop speaker. */
const FULL_GAIN = 0.16;

export class Horn {
  private context: AudioContext | null = null;
  private timer: ReturnType<typeof setInterval> | null = null;
  /** 0..1; a change is heard with the next beep. */
  volume = 0.5;

  get sounding(): boolean {
    return this.timer !== null;
  }

  start(): void {
    if (this.timer !== null) {
      return;
    }
    this.beep();
    this.timer = setInterval(() => {
      this.beep();
    }, PERIOD_MS);
  }

  stop(): void {
    if (this.timer !== null) {
      clearInterval(this.timer);
      this.timer = null;
    }
  }

  /** Stop and release the audio device; each open context holds an audio thread. */
  dispose(): void {
    this.stop();
    const context = this.context;
    this.context = null;
    context?.close().catch(() => {
      // Already closed or refused: there is nothing left to release.
    });
  }

  private beep(): void {
    const AudioContextClass = typeof window === "undefined" ? undefined : window.AudioContext;
    if (AudioContextClass === undefined) {
      return;
    }
    try {
      this.context ??= new AudioContextClass();
      const context = this.context;
      const gain = context.createGain();
      gain.gain.value = FULL_GAIN * this.volume;
      gain.connect(context.destination);
      [880, 660].forEach((frequency, index) => {
        const oscillator = context.createOscillator();
        oscillator.frequency.value = frequency;
        oscillator.connect(gain);
        const start = context.currentTime + index * 0.18;
        oscillator.start(start);
        oscillator.stop(start + 0.15);
      });
    } catch {
      // No audio device or the browser refused: the flashing banner still alerts.
    }
  }
}
