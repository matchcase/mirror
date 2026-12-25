"""GLSL 330 Core shaders for true Anisotropic EWA 3D Gaussian Splatting and 4-Sided Pepper's Ghost."""

# ---------------------------------------------------------------------------
# 1. Exact Anisotropic EWA 3D Gaussian Splatting Shaders
# ---------------------------------------------------------------------------
GAUSSIAN_VERT_SHADER = """
#version 330 core

// Per-vertex quad corner in {-1, +1}^2
layout(location = 0) in vec2 in_quad;

// Per-instance 3D Gaussian attributes (sorted back-to-front in camera depth)
layout(location = 1) in vec3 in_mean;
layout(location = 2) in vec3 in_scale;
layout(location = 3) in vec4 in_quat;    // (w, x, y, z)
layout(location = 4) in vec3 in_color;
layout(location = 5) in float in_opacity;
layout(location = 6) in vec3 in_normal;

uniform mat4 u_view;
uniform mat4 u_proj;
uniform vec2 u_viewport;     // (width, height) in pixels
uniform vec2 u_focal;        // (fx, fy) in pixels
uniform float u_rim_glow;
uniform float u_brightness;
uniform float u_contrast;
uniform float u_diffusion_energy;

out vec2 v_local;            // Mahalanobis ellipse coordinates in [-3, +3]^2
out vec3 v_color;
out float v_opacity;

mat3 quatToMat3(vec4 q) {
    float w = q.x, x = q.y, y = q.z, z = q.w;
    float xx = x * x, yy = y * y, zz = z * z;
    float xy = x * y, xz = x * z, yz = y * z;
    float wx = w * x, wy = w * y, wz = w * z;
    return mat3(
        1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz),       2.0 * (xz - wy),
        2.0 * (xy - wz),       1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx),
        2.0 * (xz + wy),       2.0 * (yz - wx),       1.0 - 2.0 * (xx + yy)
    );
}

void main() {
    if (in_opacity < 0.01) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        v_local = vec2(0.0);
        v_color = vec3(0.0);
        v_opacity = 0.0;
        return;
    }

    vec4 p_view = u_view * vec4(in_mean, 1.0);
    // OpenGL view space looks down -Z; cull points behind near plane
    if (p_view.z > -0.15) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        v_local = vec2(0.0);
        v_color = vec3(0.0);
        v_opacity = 0.0;
        return;
    }

    // 1. 3D covariance Sigma = R * S * S^T * R^T in world space
    mat3 R = quatToMat3(normalize(in_quat));
    mat3 M = mat3(
        R[0] * in_scale.x,
        R[1] * in_scale.y,
        R[2] * in_scale.z
    );
    mat3 Sigma = M * transpose(M);

    // 2. Transform Sigma into camera view space
    mat3 W = mat3(u_view);
    mat3 Sigma_v = W * Sigma * transpose(W);

    // 3. Perspective EWA Jacobian J mapping camera space -> pixel space
    float z = -p_view.z;
    float inv_z = 1.0 / z;
    float inv_z2 = inv_z * inv_z;
    // Clamp view-space tangent for stability near frustum edges
    float tx = clamp(p_view.x * inv_z, -1.3, 1.3) * z;
    float ty = clamp(p_view.y * inv_z, -1.3, 1.3) * z;

    // Columns of J (GLSL matrices are column-major)
    mat3 J = mat3(
        u_focal.x * inv_z, 0.0,               0.0,
        0.0,               u_focal.y * inv_z, 0.0,
        u_focal.x * tx * inv_z2, u_focal.y * ty * inv_z2, 0.0
    );
    mat3 T = J * Sigma_v * transpose(J);

    // 2D pixel covariance with 0.35 px EWA low-pass anti-aliasing filter
    float cov_a = T[0][0] + 0.35;
    float cov_b = T[0][1];
    float cov_c = T[1][1] + 0.35;

    // 4. Exact analytic 2x2 eigendecomposition
    float mid = 0.5 * (cov_a + cov_c);
    float det = max(cov_a * cov_c - cov_b * cov_b, 1e-6);
    float disc = sqrt(max(mid * mid - det, 0.0));
    float lambda1 = max(mid + disc, 0.15);
    float lambda2 = max(mid - disc, 0.15);

    vec2 v1;
    if (abs(cov_b) > 1e-6) {
        v1 = normalize(vec2(cov_b, lambda1 - cov_a));
    } else {
        v1 = (cov_a >= cov_c) ? vec2(1.0, 0.0) : vec2(0.0, 1.0);
    }
    vec2 v2 = vec2(-v1.y, v1.x);

    // 3-sigma oriented ellipse bounding quad (clamped to prevent huge screen-covering splats)
    float max_r = 0.30 * min(u_viewport.x, u_viewport.y);
    float r1 = min(3.0 * sqrt(lambda1), max_r);
    float r2 = min(3.0 * sqrt(lambda2), max_r);

    vec4 clip_center = u_proj * p_view;
    vec3 ndc_center = clip_center.xyz / max(clip_center.w, 1e-5);
    vec2 px_offset = in_quad.x * r1 * v1 + in_quad.y * r2 * v2;
    vec2 ndc_pos = ndc_center.xy + px_offset * (2.0 / u_viewport);

    gl_Position = vec4(ndc_pos, ndc_center.z, 1.0);
    v_local = in_quad * 3.0;

    // 5. Holographic lighting: museum sculptural key+fill light + Fresnel rim + filmic highlight shoulder
    vec3 n_view = normalize(W * normalize(in_normal));
    vec3 view_dir = normalize(-p_view.xyz);
    float ndotv = clamp(dot(n_view, view_dir), 0.0, 1.0);
    float fresnel = pow(1.0 - ndotv, 2.6);

    // Sculptural 3-point gallery lighting so cheekbones, nose bridge, and eyes carry crisp depth
    vec3 key_dir = normalize(vec3(0.32, 0.48, 0.82));
    vec3 fill_dir = normalize(vec3(-0.55, 0.10, 0.65));
    float key_l = clamp(dot(n_view, key_dir), 0.0, 1.0);
    float fill_l = clamp(dot(n_view, fill_dir), 0.0, 1.0);
    float shade = 0.56 + 0.38 * key_l + 0.12 * fill_l;

    vec3 col = in_color * shade;
    // Apply contrast and Pepper's Ghost luminance with smooth filmic highlight roll-off
    col = clamp((col - 0.5) * u_contrast + 0.5, 0.0, 1.0) * u_brightness;
    // Pearl-cyan holographic Fresnel rim light (intensifies subtly during diffusion)
    vec3 rim_tint = mix(vec3(0.58, 0.86, 1.0), vec3(0.74, 0.94, 1.0), u_diffusion_energy);
    col += rim_tint * fresnel * (u_rim_glow + 0.22 * u_diffusion_energy);
    // Soft Reinhard-like highlight shoulder prevents white blowout during diffusion peak
    col = col / (1.0 + 0.28 * col) * 1.18;

    v_color = clamp(col, 0.0, 1.05);
    v_opacity = in_opacity;
}
"""

GAUSSIAN_FRAG_SHADER = """
#version 330 core

in vec2 v_local;
in vec3 v_color;
in float v_opacity;

out vec4 fragColor;

void main() {
    float r2 = dot(v_local, v_local);
    if (r2 > 9.0) {
        discard;
    }
    float gauss = exp(-0.5 * r2);
    float alpha = min(0.99, v_opacity * gauss);
    if (alpha < 0.006) {
        discard;
    }
    // Premultiplied alpha output for exact back-to-front Porter-Duff compositing
    fragColor = vec4(v_color * alpha, alpha);
}
"""

# ---------------------------------------------------------------------------
# 2. Fullscreen Hologram Display Composer (4-Side Pyramid / Single 45° / Orbit)
# ---------------------------------------------------------------------------
COMPOSER_VERT_SHADER = """
#version 330 core
layout(location = 0) in vec2 in_pos;
layout(location = 1) in vec2 in_uv;
out vec2 v_uv;
void main() {
    gl_Position = vec4(in_pos, 0.0, 1.0);
    v_uv = in_uv;
}
"""

COMPOSER_FRAG_SHADER = """
#version 330 core

in vec2 v_uv;
out vec4 fragColor;

// 2x2 atlas texture holding up to 4 rendered 3DGS views:
//   (0, 0) bottom-left  = View 0: Front (0 deg)
//   (1, 0) bottom-right = View 1: Right (+90 deg)
//   (0, 1) top-left     = View 2: Back (180 deg)
//   (1, 1) top-right    = View 3: Left (-90 deg)
uniform sampler2D u_views_tex;
uniform int u_mode;            // 0 = pyramid4, 1 = peppers_single, 2 = orbit3d
uniform vec2 u_window_size;
uniform int u_mirror_h;        // 1 = horizontal mirror for 45-deg glass reflection
uniform int u_invert_pyramid;  // 0 = screen below inverted pyramid (head outward); 1 = screen above (head inward)
uniform float u_center_gap;    // black dead zone half-size around pyramid apex [0.05..0.32]
uniform float u_view_scale;    // quadrant scale [0.4..1.3]
uniform float u_diffusion_energy;

vec4 sample_view(int view_id, vec2 local_uv) {
    // Soft radial vignette inside each view so zero sharp rectangle border reflects on acrylic
    vec2 centered = local_uv * 2.0 - 1.0;
    if (abs(centered.x) > 1.0 || abs(centered.y) > 1.0) {
        return vec4(0.0);
    }
    if (u_mirror_h == 1) {
        local_uv.x = 1.0 - local_uv.x;
    }

    vec2 tile_origin = vec2(float(view_id % 2) * 0.5, float(view_id / 2) * 0.5);
    // Clamp slightly inside tile to prevent linear filter bleed between tiles
    vec2 uv_clamped = clamp(local_uv, vec2(0.004), vec2(0.996));
    vec4 tex = texture(u_views_tex, tile_origin + uv_clamped * 0.5);

    // Subtle soft edge fade at outermost 6% of each tile
    float edge_x = smoothstep(1.0, 0.88, abs(centered.x));
    float edge_y = smoothstep(1.0, 0.88, abs(centered.y));
    float edge = edge_x * edge_y;

    // Gentle holographic bloom halo (5-tap cross blur on bright areas, resolution-independent)
    vec2 texel = 1.0 / vec2(textureSize(u_views_tex, 0));
    vec3 blur = (
        texture(u_views_tex, tile_origin + clamp(uv_clamped + vec2( 2.0,  0.0) * texel, 0.004, 0.996) * 0.5).rgb +
        texture(u_views_tex, tile_origin + clamp(uv_clamped + vec2(-2.0,  0.0) * texel, 0.004, 0.996) * 0.5).rgb +
        texture(u_views_tex, tile_origin + clamp(uv_clamped + vec2( 0.0,  2.0) * texel, 0.004, 0.996) * 0.5).rgb +
        texture(u_views_tex, tile_origin + clamp(uv_clamped + vec2( 0.0, -2.0) * texel, 0.004, 0.996) * 0.5).rgb
    ) * 0.25;
    float glow_amt = 0.09 + 0.14 * u_diffusion_energy;
    vec3 col = tex.rgb + max(blur - 0.24, vec3(0.0)) * glow_amt;
    return vec4(col * edge, tex.a * edge);
}

void main() {
    // Map window coordinates into centered square coordinate space [-1, 1]^2
    // preserving exact 1:1 aspect ratio so the 4-sided pyramid stays geometrically square!
    float min_dim = min(u_window_size.x, u_window_size.y);
    vec2 px = v_uv * u_window_size - 0.5 * u_window_size;
    vec2 p = px / (0.5 * min_dim);  // [-1, 1] along shortest axis

    if (u_mode == 1 || u_mode == 2) {
        // Single 45-degree Pepper's Ghost pane OR interactive 3D Orbit view (uses View 0)
        vec2 local = p / max(u_view_scale * 1.12, 0.1) * 0.5 + 0.5;
        vec4 c = sample_view(0, local);
        fragColor = vec4(c.rgb, 1.0);
        return;
    }

    // --- 4-Sided Pepper's Ghost Pyramid Cross Layout ---
    // Each quadrant spans from the black center gap out to the square edge.
    float gap = clamp(u_center_gap, 0.04, 0.36);
    float quad_half = 0.5 * (1.0 - gap) * u_view_scale;
    float center_dist = gap + quad_half;

    // 45-degree diagonal mask cleanly partitions the 4 pyramid faces without overlap
    float ax = abs(p.x);
    float ay = abs(p.y);
    vec4 out_col = vec4(0.0);

    // Bottom sector (p.y < -ax): Front view (0 deg) for South viewer
    if (p.y < -ax) {
        vec2 rel = (p - vec2(0.0, -center_dist)) / max(quad_half, 0.05);
        // When screen is BELOW inverted pyramid (u_invert_pyramid==0):
        //   center (rel.y = +1) reflects LOW (shoulders, v=0); outer edge (rel.y = -1) reflects HIGH (head, v=1)!
        // When screen is ABOVE upright pyramid (u_invert_pyramid==1):
        //   center (rel.y = +1) reflects HIGH (head, v=1); outer edge (rel.y = -1) reflects LOW (shoulders, v=0)!
        vec2 uv_q = (u_invert_pyramid == 0)
            ? vec2(rel.x * 0.5 + 0.5, -rel.y * 0.5 + 0.5)
            : vec2(-rel.x * 0.5 + 0.5, rel.y * 0.5 + 0.5);
        out_col = sample_view(0, uv_q);
    }
    // Top sector (p.y > ax): Back view (180 deg) for North viewer
    else if (p.y > ax) {
        vec2 rel = (p - vec2(0.0, center_dist)) / max(quad_half, 0.05);
        vec2 uv_q = (u_invert_pyramid == 0)
            ? vec2(-rel.x * 0.5 + 0.5, rel.y * 0.5 + 0.5)
            : vec2(rel.x * 0.5 + 0.5, -rel.y * 0.5 + 0.5);
        out_col = sample_view(2, uv_q);
    }
    // Right sector (p.x > ay): Right profile (+90 deg) for East viewer
    else if (p.x > ay) {
        vec2 rel = (p - vec2(center_dist, 0.0)) / max(quad_half, 0.05);
        vec2 uv_q = (u_invert_pyramid == 0)
            ? vec2(rel.y * 0.5 + 0.5, rel.x * 0.5 + 0.5)
            : vec2(-rel.y * 0.5 + 0.5, -rel.x * 0.5 + 0.5);
        out_col = sample_view(1, uv_q);
    }
    // Left sector (p.x < -ay): Left profile (-90 deg) for West viewer
    else if (p.x < -ay) {
        vec2 rel = (p - vec2(-center_dist, 0.0)) / max(quad_half, 0.05);
        vec2 uv_q = (u_invert_pyramid == 0)
            ? vec2(-rel.y * 0.5 + 0.5, -rel.x * 0.5 + 0.5)
            : vec2(rel.y * 0.5 + 0.5, rel.x * 0.5 + 0.5);
        out_col = sample_view(3, uv_q);
    }

    // Soft feather along the 45-degree trapezoid diagonals so wide shoulders melt into black void
    float diag_dist = abs(ay - ax);
    float diag_fade = smoothstep(0.0, 0.055, diag_dist);

    // Pure #000000 black background everywhere outside the hologram!
    fragColor = vec4(out_col.rgb * diag_fade, 1.0);
}
"""

# Simple RGBA overlay blit shader for the toggleable Operator Studio HUD
OVERLAY_FRAG_SHADER = """
#version 330 core
in vec2 v_uv;
uniform sampler2D u_hud_tex;
out vec4 fragColor;
void main() {
    // Flip Y for pygame/numpy top-down images
    fragColor = texture(u_hud_tex, vec2(v_uv.x, 1.0 - v_uv.y));
}
"""
