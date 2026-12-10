function fig_containment_paper(matf, out, nsnap, vw, aspect)
% Yang et al., IEEE T-Cyb 2025, Figs. 4, 14 스타일의 containment 3D 그림. UAV p_i 와 virtual leader p_0^(j) 는
% 실선 (MATLAB 기본 색), leader 삼각형 (containment 영역)은 nsnap 시각마다 빨간 점선, UAV 삼각형은 가는 검정 점선.
%   matf = <run>/matlab_data.mat (scripts/field/export_matlab.py). x = north, y = east, z = 높이 [m], x / y 원점은
%   시작 때 leader 무게중심. vw = [azimuth elevation], aspect = pbaspect (생략 가능).
if nargin < 3 || isempty(nsnap), nsnap = 7; end
if nargin < 4 || isempty(vw), vw = [-60 22]; end
D = load(matf); t = D.t(:);
P = cat(3, D.p(:, :, 1), D.p(:, :, 2), -D.p(:, :, 3));
L = cat(3, D.lead(:, :, 1), D.lead(:, :, 2), -D.lead(:, :, 3));
c0 = squeeze(mean(L(1, :, :), 2));
for j = 1:2
    P(:, :, j) = P(:, :, j) - c0(j); L(:, :, j) = L(:, :, j) - c0(j);
end
C = lines(7);
fig = figure('Visible', 'off', 'Units', 'inches', 'Position', [1 1 3.5 3.0], 'Color', 'w');
ax = axes(fig, 'Units', 'normalized', 'Position', [0.13 0.12 0.80 0.83]); hold(ax, 'on');
h = gobjects(1, 6);
for k = 1:3
    h(k) = plot3(ax, P(:, k, 1), P(:, k, 2), P(:, k, 3), '-', 'Color', C(k, :), 'LineWidth', 1.1);
end
for k = 1:3
    h(3 + k) = plot3(ax, L(:, k, 1), L(:, k, 2), L(:, k, 3), '-', 'Color', C(3 + k, :), 'LineWidth', 1.1);
end
for T = linspace(t(1), t(end), nsnap)
    [~, m] = min(abs(t - T));
    Lt = squeeze(L(m, [1 2 3 1], :)); Pt = squeeze(P(m, [1 2 3 1], :));
    plot3(ax, Lt(:, 1), Lt(:, 2), Lt(:, 3), '--', 'Color', [1 0 0], 'LineWidth', 0.9, 'HandleVisibility', 'off');
    plot3(ax, Pt(:, 1), Pt(:, 2), Pt(:, 3), '--', 'Color', [0 0 0], 'LineWidth', 0.5, 'HandleVisibility', 'off');
end
nm = {'$p_1$', '$p_2$', '$p_3$', '$p_0^{(1)}$', '$p_0^{(2)}$', '$p_0^{(3)}$'};
lg = legend(ax, h, nm, 'Interpreter', 'latex', 'NumColumns', 2, 'Location', 'northwest', 'FontSize', 8, ...
            'Box', 'on', 'EdgeColor', [0 0 0], 'LineWidth', 0.6);
lg.ItemTokenSize = [16 6];
set(ax, 'FontName', 'Times New Roman', 'FontSize', 8, 'FontWeight', 'bold', 'LineWidth', 0.8, 'TickDir', 'in', ...
    'Box', 'off', 'XGrid', 'off', 'YGrid', 'off', 'ZGrid', 'off');
xlabel(ax, '$\mathbf{p_x}$\textbf{(m)}', 'Interpreter', 'latex', 'FontSize', 9);
ylabel(ax, '$\mathbf{p_y}$\textbf{(m)}', 'Interpreter', 'latex', 'FontSize', 9);
zlabel(ax, '$\mathbf{p_z}$\textbf{(m)}', 'Interpreter', 'latex', 'FontSize', 9);
axis(ax, 'tight'); view(ax, vw(1), vw(2));
if nargin >= 5 && ~isempty(aspect), pbaspect(ax, aspect); end
save_fig(fig, out); close(fig);
end
