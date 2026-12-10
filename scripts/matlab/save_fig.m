function save_fig(fig, out)
% PDF (vector), PNG (300 dpi), FIG (편집용)로 저장한다. 그림은 데이터에서 다시 만들므로 덮어쓴다.
exportgraphics(fig, [out '.pdf'], 'ContentType', 'vector');
exportgraphics(fig, [out '.png'], 'Resolution', 300);
set(fig, 'CreateFcn', 'set(gcbo, ''Visible'', ''on'')'); savefig(fig, [out '.fig']);
fprintf('saved %s\n', out);
end
