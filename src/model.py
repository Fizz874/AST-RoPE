import math
import types
import torch
import torch.nn as nn
from transformers import ASTForAudioClassification
from transformers.models.audio_spectrogram_transformer.modeling_audio_spectrogram_transformer import (
    ALL_ATTENTION_FUNCTIONS,
    eager_attention_forward,
)

MODEL_NAME = "MIT/ast-finetuned-audioset-10-10-0.4593"


def get_mel_log_freq_coords(
    f_dim: int = 12,
    n_mels: int = 128,
    patch_size: int = 16,
    stride: int = 10,
    f_min: float = 20.0,
    f_max: float = 8000.0,
) -> torch.Tensor:
    """
    Wylicza współrzędne log2(f_p) [w oktawach] dla środków f_dim kafelków na skali Kaldi Mel.
    Kafelek p obejmuje biny [p*stride, p*stride + patch_size - 1], środek: p*stride + (patch_size - 1) / 2.
    """
    mel_lo = 1127.0 * math.log(1.0 + f_min / 700.0)
    mel_hi = 1127.0 * math.log(1.0 + f_max / 700.0)

    coords = []
    half_span = (patch_size - 1) / 2.0
    for p in range(f_dim):
        bin_center = p * stride + half_span
        mel_val = mel_lo + ((bin_center + 1.0) / (n_mels + 1.0)) * (mel_hi - mel_lo)
        freq_hz = 700.0 * (math.exp(mel_val / 1127.0) - 1.0)
        coords.append(math.log2(freq_hz))
    return torch.tensor(coords, dtype=torch.float32)


def get_2d_rope(head_dim: int, f_dim: int, t_dim: int, base: float = 10000.0, log_freq: bool = False):
    """
    Generuje tablice cos i sin o kształcie (f_dim * t_dim, head_dim) dla osiowego 2D RoPE.
    Pierwsza połowa head_dim koduje oś częstotliwości (F), druga oś czasu (T).
    Gdy log_freq=True, oś F używa log2(f_p) zamiast indeksów 0..f_dim-1.
    """
    assert head_dim % 4 == 0, "head_dim musi być podzielne przez 4 (2 osie × pary 2D)."
    d_half = head_dim // 2

    inv_freq = 1.0 / (base ** (torch.arange(0, d_half, 2).float() / d_half))
    pos_f = get_mel_log_freq_coords(f_dim=f_dim) if log_freq else torch.arange(f_dim).float()
    pos_t = torch.arange(t_dim).float()

    angles_f = torch.outer(pos_f, inv_freq)
    angles_t = torch.outer(pos_t, inv_freq)

    grid_f = angles_f[:, None, :].expand(f_dim, t_dim, -1)
    grid_t = angles_t[None, :, :].expand(f_dim, t_dim, -1)
    grid_angles = torch.cat([grid_f, grid_t], dim=-1)

    # Kolejność row-major (najpierw F, potem T) zgodna z ASTPatchEmbeddings.forward
    seq_angles = grid_angles.reshape(f_dim * t_dim, d_half)
    cos = torch.repeat_interleave(torch.cos(seq_angles), 2, dim=-1)
    sin = torch.repeat_interleave(torch.sin(seq_angles), 2, dim=-1)
    return cos, sin


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Obraca każdą parę współrzędnych (a, b) -> (-b, a)."""
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def apply_2d_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Stosuje obrót 2D RoPE do wektorów Q lub K z zachowaniem typu (np. bfloat16)."""
    return (x * cos.to(x.dtype)) + (rotate_half(x) * sin.to(x.dtype))


def _rope_attention_forward(
    self,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    **kwargs,
):
    """Zastępczy forward dla ASTAttention z rotacją 2D RoPE na kafelkach (indeksy 2:)."""
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    # Tokeny specjalne [CLS] i [DIST] (:2) zostają bez rotacji
    q_special, q_patches = query_states[:, :, :2, :], query_states[:, :, 2:, :]
    k_special, k_patches = key_states[:, :, :2, :], key_states[:, :, 2:, :]
    query_states = torch.cat([q_special, apply_2d_rope(q_patches, self.rope_cos, self.rope_sin)], dim=2)
    key_states = torch.cat([k_special, apply_2d_rope(k_patches, self.rope_cos, self.rope_sin)], dim=2)

    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, eager_attention_forward
    )

    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=0.0 if not self.training else self.attention_dropout,
        scaling=self.scaling,
        **kwargs,
    )

    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


def inject_2d_rope(
    model: ASTForAudioClassification,
    f_dim: int = 12,
    t_dim: int = 39,
    base: float = 10000.0,
    log_freq: bool = False,
):
    """
    Wyłącza statyczne pozycje APE (zeruje i zamraża) oraz wstrzykuje 2D RoPE
    do wszystkich warstw uwagi w modelu AST.
    """
    pos_embed = model.audio_spectrogram_transformer.embeddings.position_embeddings
    pos_embed.data.zero_()
    pos_embed.requires_grad = False

    head_dim = model.audio_spectrogram_transformer.layers[0].attention.head_dim
    cos, sin = get_2d_rope(head_dim=head_dim, f_dim=f_dim, t_dim=t_dim, base=base, log_freq=log_freq)

    for layer in model.audio_spectrogram_transformer.layers:
        attn = layer.attention
        attn.register_buffer("rope_cos", cos, persistent=False)
        attn.register_buffer("rope_sin", sin, persistent=False)
        attn.forward = types.MethodType(_rope_attention_forward, attn)


def build_ast_model(num_classes=4, use_rope=False, log_freq=False, max_length=398, device=None):
    """
    Buduje i konfiguruje model AST zoptymalizowany pod długość 398 klatek:
    - Model A/B (use_rope=False): przycięte statyczne wagi pozycji APE z 1214 do 470 tokenów
    - Model C (use_rope=True, log_freq=False): standardowe 2D RoPE (0..11)
    - Model C2 (use_rope=True, log_freq=True): Log-Frequency 2D RoPE (log2(f_p))
    - Wymiana warstwy klasyfikacyjnej na num_classes klas instrumentów
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = ASTForAudioClassification.from_pretrained(MODEL_NAME)

    f_dim = 12
    t_dim = (max_length - 16) // 10 + 1

    # 1. Przycięcie osi czasu APE z 1024 do max_length (398 klatek daje 39 kafelków)
    if max_length != 1024:
        orig_pos = model.audio_spectrogram_transformer.embeddings.position_embeddings.data  # (1, 1214, 768)
        cls_dist = orig_pos[:, :2, :]  # (1, 2, 768) - tokeny specjalne [CLS] i [DIST]
        patches = orig_pos[:, 2:, :]    # (1, 1212, 768)

        # Siatka 2D: (1, F=12, T=101, 768)
        patches_grid = patches.view(1, f_dim, 101, -1)
        patches_cut = patches_grid[:, :, :t_dim, :]  # (1, 12, 39, 768)
        new_patches = patches_cut.reshape(1, f_dim * t_dim, -1)  # (1, 468, 768)

        new_pos_embed = torch.cat([cls_dist, new_patches], dim=1)  # (1, 470, 768)
        model.audio_spectrogram_transformer.embeddings.position_embeddings = nn.Parameter(new_pos_embed)
        model.config.max_length = max_length

    # 2. Opcjonalne wstrzyknięcie 2D RoPE (Model C / C2)
    if use_rope:
        inject_2d_rope(model, f_dim=f_dim, t_dim=t_dim, log_freq=log_freq)

    # 3. Wymiana głowicy klasyfikacyjnej na num_classes klas
    model.classifier.dense = nn.Linear(model.config.hidden_size, num_classes)
    model.num_labels = num_classes

    model.to(device)
    return model

