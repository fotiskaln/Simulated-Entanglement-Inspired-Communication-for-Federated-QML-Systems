%data
activation_rates = categorical({'100%', '75%', '50%', '25%', '12.5%'});
activation_rates = reordercats(activation_rates, {'100%', '75%', '50%', '25%', '12.5%'});

%declarations
executions = [
    1824, 1824; 
    1376, 1376; 
    928,  928; 
    480,  480; 
    288,  288
];

%plotting
figure('Position', [200, 200, 700, 450]);
b = bar(activation_rates, executions, 'grouped');

b(1).FaceColor = [0.15, 0.35, 0.60];
b(2).FaceColor = [0.85, 0.40, 0.15];

for i = 1:length(b)
    xtips = b(i).XEndPoints;
    ytips = b(i).YEndPoints;
    labels = string(b(i).YData);
    text(xtips, ytips, labels, 'HorizontalAlignment', 'center', ...
        'VerticalAlignment', 'bottom', 'FontName', 'Times New Roman', 'FontSize', 10);
end

%formatting
ylabel('Circuit Executions per Step', 'FontName', 'Times New Roman', 'FontSize', 12);
xlabel('Activation Rate', 'FontName', 'Times New Roman', 'FontSize', 12);
title('Measured vs Theoretical QPU Cost (Parameter-Shift)', 'FontName', 'Times New Roman', 'FontSize', 14);
legend('Measured (PennyLane Tracker)', 'Theoretical (2K+1)B', 'Location', 'northeast', 'FontName', 'Times New Roman', 'FontSize', 11);
grid on;
set(gca, 'FontName', 'Times New Roman', 'FontSize', 11);