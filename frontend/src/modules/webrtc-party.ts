/**
 * WebRTC Party module — screen share + video preview helpers.
 * Works with Electron standalone and browser party windows.
 */

export interface PartyPeer {
  id: string;
  label?: string;
}

export interface PartySessionOptions {
  iceServers?: RTCIceServer[];
  onTrack?: (ev: RTCTrackEvent) => void;
  onConnectionState?: (state: RTCPeerConnectionState) => void;
}

export class WebRTCPartySession {
  private pc: RTCPeerConnection;
  private localStream: MediaStream | null = null;

  constructor(private opts: PartySessionOptions = {}) {
    this.pc = new RTCPeerConnection({
      iceServers: opts.iceServers ?? [{ urls: "stun:stun.l.google.com:19302" }],
    });
    this.pc.ontrack = (ev) => opts.onTrack?.(ev);
    this.pc.onconnectionstatechange = () =>
      opts.onConnectionState?.(this.pc.connectionState);
  }

  async shareScreen(): Promise<MediaStream> {
    const stream = await navigator.mediaDevices.getDisplayMedia({
      video: true,
      audio: true,
    });
    this.localStream = stream;
    for (const track of stream.getTracks()) {
      this.pc.addTrack(track, stream);
    }
    return stream;
  }

  async shareCamera(): Promise<MediaStream> {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: true,
      audio: true,
    });
    this.localStream = stream;
    for (const track of stream.getTracks()) {
      this.pc.addTrack(track, stream);
    }
    return stream;
  }

  async createOffer(): Promise<RTCSessionDescriptionInit> {
    const offer = await this.pc.createOffer();
    await this.pc.setLocalDescription(offer);
    return offer;
  }

  async acceptOffer(offer: RTCSessionDescriptionInit): Promise<RTCSessionDescriptionInit> {
    await this.pc.setRemoteDescription(offer);
    const answer = await this.pc.createAnswer();
    await this.pc.setLocalDescription(answer);
    return answer;
  }

  async acceptAnswer(answer: RTCSessionDescriptionInit): Promise<void> {
    await this.pc.setRemoteDescription(answer);
  }

  stop(): void {
    this.localStream?.getTracks().forEach((t) => t.stop());
    this.localStream = null;
    this.pc.close();
  }
}

export default WebRTCPartySession;
