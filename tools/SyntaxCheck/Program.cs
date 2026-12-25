// 解析目录里的每个 .cs 文件，打印“通过的文件数/文件总数”。
// 通过的条件：没有语法错误，并且第一个方法的方法体里至少有一条语句（空方法体不算）。
// 只检查语法：类型不存在、没有返回值之类的编译错误不算。

using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;

if (args.Length != 1)
{
    Console.Error.WriteLine("用法：SyntaxCheck <目录>");
    return 1;
}

var files = Directory.GetFiles(args[0], "*.cs");
if (files.Length == 0)
{
    Console.Error.WriteLine($"{args[0]} 里没有 .cs 文件");
    return 1;
}

Console.WriteLine($"{files.Count(Passes)}/{files.Length}");
return 0;

static bool Passes(string file)
{
    var tree = CSharpSyntaxTree.ParseText(File.ReadAllText(file));
    if (tree.GetDiagnostics().Any(diagnostic => diagnostic.Severity == DiagnosticSeverity.Error))
    {
        return false;
    }

    var method = tree.GetRoot().DescendantNodes().OfType<MethodDeclarationSyntax>().FirstOrDefault();
    return method?.Body?.Statements.Any(statement => statement is not EmptyStatementSyntax) == true;
}
