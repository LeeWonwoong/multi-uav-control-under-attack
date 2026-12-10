% 논문 스타일 containment 그림 (Yang et al., IEEE T-Cyb 2025, Figs. 4 / 6 / 14)을 만든다. 열린 MATLAB 에서:
%     addpath <repo>/scripts/matlab; make_paper_figs
% 데이터: <run>/matlab_data.mat (scripts/field/export_matlab.py). 출력: results/figs_matlab/paper/ (PDF, PNG, FIG).
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
od = fullfile(root, 'results', 'figs_matlab', 'paper'); if ~isfolder(od), mkdir(od); end
warning('off', 'MATLAB:print:ContentTypeImageSuggested');
runs = { % 데이터 폴더                                    이름        snapshot 수  view [az el]
    'results/swarm_isaac/sweep1203/V_sweep',              'V_sweep',  7,         [-60 22]
    'results/swarm_isaac/sweep1203/H_sweep',              'H_sweep',  7,         [-60 22]
};
for j = 1:size(runs, 1)
    f = fullfile(root, runs{j, 1}, 'matlab_data.mat');
    if ~isfile(f), fprintf('skip %s (no %s)\n', runs{j, 2}, f); continue; end
    fig_containment_paper(f, fullfile(od, [runs{j, 2} '_3d']), runs{j, 3}, runs{j, 4});
    fig_containment_err(f, fullfile(od, [runs{j, 2} '_err']));
end
