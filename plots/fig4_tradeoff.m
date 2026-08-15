%data
executions = [480, 928, 1824]; % x axis
%1.0 goes here
accuracy = [0.5045, 0.5017, 0.5046]; % y axis
labels = {'25% Rate', '50% Rate', '100% Rate (Baseline)'};

%plotting
figure('Position', [300, 300, 650, 450]);
plot(executions, accuracy, '--', 'Color', [0.6, 0.6, 0.6], 'LineWidth', 1.5); hold on;
scatter(executions, accuracy, 120, [0.15, 0.35, 0.60], 'filled', 'MarkerEdgeColor', 'k'); 

for i = 1:length(executions)
    text(executions(i), accuracy(i) + 0.03, labels{i}, ...
        'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom', ...
        'FontName', 'Times New Roman', 'FontSize', 11, 'FontWeight', 'bold');
end

%formatting
xlabel('Circuit Executions per Step', 'FontName', 'Times New Roman', 'FontSize', 12);
ylabel('Final Test Accuracy', 'FontName', 'Times New Roman', 'FontSize', 12);
title('Accuracy Maintenance vs. Computational Cost', 'FontName', 'Times New Roman', 'FontSize', 14);
grid on;
set(gca, 'FontName', 'Times New Roman', 'FontSize', 11);

xlim([200, 2100]);
ylim([0.0, 0.8]);