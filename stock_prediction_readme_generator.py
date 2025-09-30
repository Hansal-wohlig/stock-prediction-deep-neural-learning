import os


class ReadmeGenerator:
    def __init__(self, base_url, project_folder, short_name):
        self.base_url = base_url
        self.project_folder = project_folder
        self.short_name = short_name.strip().replace('.', '').replace(' ', '%20')

    def write(self):
        my_file = open(os.path.join(self.project_folder, 'README.md'), "w+")
        # If base_url is provided, write absolute URLs; otherwise write local relative paths
        if self.base_url:
            prefix = self.base_url + self.project_folder + '/'
            my_file.write('![](' + prefix + self.short_name + '_price.png)\n')
            my_file.write('![](' + prefix + self.short_name + '_hist.png)\n')
            my_file.write('![](' + prefix + self.short_name + '_prediction.png)\n')
            my_file.write('![](' + prefix + 'MSE.png)\n')
            my_file.write('![](' + prefix + 'loss.png)\n')
        else:
            my_file.write('![](' + self.short_name + '_price.png)\n')
            my_file.write('![](' + self.short_name + '_hist.png)\n')
            my_file.write('![](' + self.short_name + '_prediction.png)\n')
            my_file.write('![](MSE.png)\n')
            my_file.write('![](loss.png)\n')