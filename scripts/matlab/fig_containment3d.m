function fig_containment3d(matf, out, mode, tsnap, hull)
% containment 비행의 논문용 3D 그림.
%   기체 경로는 점선, 세 기체의 중심은 실선 (공격 중에는 빨강). tsnap s 마다 snapshot: leader 삼각형 (점선)과
%   기체 (사각형 / 원 / 삼각형)를 가는 선으로 잇는다. hull = 'snap' (기본, snapshot 마다 leader 삼각형을 채운다)
%   | 'tube' (leader 삼각형이 시간에 따라 쓸고 간 면을 반투명 tube 로).
%   matf = <run>/matlab_data.mat (scripts/field/export_matlab.py). mode = 'all' (panel 하나) | 'laps' (바퀴마다
%   panel 하나, helix 의 바퀴가 겹치지 않게). 축: x = north, y = east, z = 높이 [m], 원점 = hover 중심.
if nargin < 3 || isempty(mode), mode = 'all'; end
if nargin < 4 || isempty(tsnap), tsnap = 6; end
if nargin < 5 || isempty(hull), hull = 'snap'; end   % 'snap' = snapshot 마다 채운 leader 삼각형 | 'tube' = 시간에 따라 쓸고 간 면
D = load(matf);
t = D.t(:); c0 = D.centre(:)';
X = @(A) cat(3, A(:, :, 1) - c0(1), A(:, :, 2) - c0(2), -A(:, :, 3));
P = X(D.p); L = X(D.lead); atk = any(D.atk > 0.5, 2);
C = squeeze(mean(P, 2)); Lc = squeeze(mean(L, 2));
if strcmp(mode, 'laps')                                   % leader 무게중심의 각도로 바퀴 경계를 찾는다
    th = unwrap(atan2(Lc(:, 2), Lc(:, 1))); rr = hypot(Lc(:, 1), Lc(:, 2));
    k0 = find(rr > 0.9 * max(rr), 1); s = sign(th(end) - th(1));
    kb = find(s * (th - th(k0)) >= 2 * pi, 1);
    parts = {1:kb, kb:numel(t)}; names = {'(a) lap 1', '(b) lap 2'};
    fig = figure('Visible', 'off', 'Units', 'inches', 'Position', [1 1 7.16 3.0], 'Color', 'w');
    tl = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
else
    parts = {1:numel(t)}; names = {''};
    fig = figure('Visible', 'off', 'Units', 'inches', 'Position', [1 1 3.5 3.0], 'Color', 'w');
    tl = tiledlayout(fig, 1, 1, 'Padding', 'compact');
end
lo = min([reshape(P, [], 3); reshape(L, [], 3)]) - 0.3; hi = max([reshape(P, [], 3); reshape(L, [], 3)]) + 0.3;
for j = 1:numel(parts)
    ax = nexttile(tl); hold(ax, 'on'); style_axes(ax);
    h = draw(ax, t, P, L, C, atk, parts{j}, tsnap, hull);
    xlim(ax, [lo(1) hi(1)]); ylim(ax, [lo(2) hi(2)]); zlim(ax, [max(0, lo(3)) hi(3)]);
    daspect(ax, [1 1 1 / 1.4]); view(ax, -38, 22);          % 높이를 1.4 배로 그린다 (방 높이 3.5 m)
    xlabel(ax, 'x (m)'); ylabel(ax, 'y (m)'); zlabel(ax, 'z (m)');
    if ~isempty(names{j}), title(ax, names{j}, 'FontSize', 8, 'FontWeight', 'normal'); end
    if j == 1
        lg = legend(ax, h, {'leaders'' hull', 'virtual leaders', 'UAV 1', 'UAV 2', 'UAV 3', 'centre', 'attack'}, 'Location', 'northwest', ...
                    'FontSize', 6.5, 'Box', 'on', 'EdgeColor', [0.15 0.15 0.15], 'LineWidth', 0.5, 'NumColumns', 2);
        lg.ItemTokenSize = [14 6];
    end
end
save_fig(fig, out); close(fig);
end

function h = draw(ax, t, P, L, C, atk, ii, tsnap, hull)
COL = [0 0.447 0.741; 0.850 0.325 0.098; 0.929 0.694 0.125]; MK = {'s', 'o', '^'};
HULL = [0.55 0.60 0.68];
st = max(1, round(0.25 / median(diff(t))));              % tube: 0.25 s 마다 고리 하나
q = ii(1:st:end); if q(end) ~= ii(end), q(end + 1) = ii(end); end
E = [1 2; 2 3; 3 1];
for e = 1:3 * strcmp(hull, 'tube')
    a = E(e, 1); b = E(e, 2);
    surf(ax, [L(q, a, 1) L(q, b, 1)], [L(q, a, 2) L(q, b, 2)], [L(q, a, 3) L(q, b, 3)], 'FaceColor', HULL, ...
         'FaceAlpha', 0.13, 'EdgeColor', 'none', 'HandleVisibility', 'off');
end
hh = patch(ax, NaN, NaN, NaN, HULL, 'FaceAlpha', 0.3, 'EdgeColor', 'none');
hv = gobjects(1, 3);
for k = 1:3
    plot3(ax, P(ii, k, 1), P(ii, k, 2), P(ii, k, 3), ':', 'Color', COL(k, :), 'LineWidth', 0.8, 'HandleVisibility', 'off');
    plot3(ax, L(ii, k, 1), L(ii, k, 2), L(ii, k, 3), '-', 'Color', [0.72 0.72 0.72], 'LineWidth', 0.4, 'HandleVisibility', 'off');
end
ts = t(ii(1)):tsnap:t(ii(end));                              % snapshot 시각
for T = ts
    [~, m] = min(abs(t - T));
    Lt = squeeze(L(m, [1 2 3 1], :)); Pt = squeeze(P(m, [1 2 3 1], :));
    if strcmp(hull, 'snap')
        patch(ax, Lt(1:3, 1), Lt(1:3, 2), Lt(1:3, 3), HULL, 'FaceAlpha', 0.16, 'EdgeColor', 'none', 'HandleVisibility', 'off');
    end
    plot3(ax, Lt(:, 1), Lt(:, 2), Lt(:, 3), '--', 'Color', [0.45 0.45 0.45], 'LineWidth', 0.5, 'HandleVisibility', 'off');
    plot3(ax, Lt(1:3, 1), Lt(1:3, 2), Lt(1:3, 3), 'd', 'MarkerSize', 3, 'MarkerFaceColor', [0.45 0.45 0.45], ...
          'MarkerEdgeColor', 'none', 'HandleVisibility', 'off');
    plot3(ax, Pt(:, 1), Pt(:, 2), Pt(:, 3), '-', 'Color', [0.2 0.2 0.2 0.6], 'LineWidth', 0.5, 'HandleVisibility', 'off');
    for k = 1:3
        plot3(ax, P(m, k, 1), P(m, k, 2), P(m, k, 3), MK{k}, 'MarkerSize', 4, 'MarkerFaceColor', COL(k, :), ...
              'MarkerEdgeColor', [0.15 0.15 0.15], 'LineWidth', 0.3, 'HandleVisibility', 'off');
    end
end
for k = 1:3
    hv(k) = plot3(ax, NaN, NaN, NaN, [':' MK{k}], 'Color', COL(k, :), 'MarkerFaceColor', COL(k, :), ...
                  'MarkerEdgeColor', [0.15 0.15 0.15], 'MarkerSize', 4, 'LineWidth', 0.8);
end
hc = plot3(ax, C(ii, 1), C(ii, 2), C(ii, 3), '-', 'Color', [0.1 0.1 0.1], 'LineWidth', 1.2);
Ca = C(ii, :); Ca(~atk(ii), :) = NaN;
ha = plot3(ax, Ca(:, 1), Ca(:, 2), Ca(:, 3), '-', 'Color', [0.85 0 0], 'LineWidth', 1.4);
hl = plot3(ax, NaN, NaN, NaN, '-d', 'Color', [0.6 0.6 0.6], 'MarkerFaceColor', [0.45 0.45 0.45], ...
           'MarkerEdgeColor', 'none', 'MarkerSize', 3, 'LineWidth', 0.4);
h = [hh hl hv hc ha];
end
