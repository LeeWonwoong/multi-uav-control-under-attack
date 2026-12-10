function fig_containment_err(matf, out)
% UAV 마다 containment 오차 |p_i - (W L)_i| [m] (논문 Fig. 6 스타일, UAV 마다 panel 하나), 공격 구간은 연한 빨강.
D = load(matf); t = D.t(:);
e = sqrt(sum((D.p - D.spot) .^ 2, 3));                 % n x 3
A = D.atk > 0.5;
C = lines(3);
yl = [0, max(0.05, 1.15 * max(e(:)))];
fig = figure('Visible', 'off', 'Units', 'inches', 'Position', [1 1 3.5 2.6], 'Color', 'w');
tl = tiledlayout(fig, 3, 1, 'TileSpacing', 'tight', 'Padding', 'compact');
for k = 1:3
    ax = nexttile(tl); hold(ax, 'on');
    d = diff([0; A(:, k); 0]); s = find(d == 1); f = find(d == -1) - 1;
    for q = 1:numel(s)
        patch(ax, t([s(q) f(q) f(q) s(q)]), yl([1 1 2 2]), [1 0.85 0.85], 'EdgeColor', 'none', 'HandleVisibility', 'off');
    end
    plot(ax, t, e(:, k), '-', 'Color', C(k, :), 'LineWidth', 1.0);
    ylim(ax, yl); xlim(ax, [t(1) t(end)]);
    set(ax, 'FontName', 'Times New Roman', 'FontSize', 8, 'Box', 'on', 'TickDir', 'in', 'Layer', 'top', 'LineWidth', 0.6);
    ylabel(ax, sprintf('$\\|e_%d\\|$ (m)', k), 'Interpreter', 'latex');
    if k < 3, ax.XTickLabel = []; end
end
xlabel(ax, 'Time (s)', 'FontName', 'Times New Roman');
save_fig(fig, out); close(fig);
end
