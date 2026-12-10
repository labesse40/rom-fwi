import numpy as np
from copy import deepcopy

from .acquisition import Acquisition2D
from .shot import Source2D, SourceSet2D, Receiver2D, ReceiverSet2D, Shot2D


class EquispacedAcquisition2D(Acquisition2D):
    """
    Define a 2D acquisition with: \
        n equispaced lines of equispaced sources and m equispaced lines of equispaced receivers
    The receiver set is the same for all shots
    """
    def __init__(self,
                 dt=None,
                 **kwargs):
        """
        Parameters
        -----------
            dt : float
                Timestep
            kwargs : keyword arguments for acquisition function
                start_first_source_line
                end_first_source_line
                start_last_source_line
                end_last_source_line
                start_first_receivers_line
                end_first_receivers_line
                start_last_receivers_line
                end_last_receivers_line
                number_of_source_lines
                sources_per_line
                number_of_receiver_lines
                receivers_per_line
        """
        super().__init__(dt, **kwargs)
        self.type = "equispaced_acquisition"


    def acquisition(self,
                    start_first_source_line,
                    end_first_source_line,
                    start_first_receivers_line,
                    end_first_receivers_line,
                    start_last_source_line=None,
                    end_last_source_line=None,
                    start_last_receivers_line=None,
                    end_last_receivers_line=None,
                    number_of_source_lines=1,
                    sources_per_line=1,
                    number_of_receiver_lines=1,
                    receivers_per_line=1,
                    **kwargs):
        """
        Set the shots configurations

        Parameters
        ----------
            start_first_source_line : list of len 2
                Coordinates of the first source of the first source line
            end_first_source_line : list of len 2
                Coordinates of the last source of the first source line
            start_last_source_line : list of len 2
                Coordinates of the first source of the last source line
            end_last_source_line : list of len 2
                Coordinates of the last source of the last source line
            start_first_receivers_line : list of len 2
                Coordinates of the first receiver of the first receiver line
            end_first_receivers_line : list of len 2
                Coordinates of the last receiver of the first receiver line
            start_last_receivers_line : list of len 2
                Coordinates of the first receiver of the last receiver line
            end_last_receivers_line : list of len 2
                Coordinates of the last receiver of the last receiver line
            number_of_source_lines : int
                Number of source lines \
                Default is 1
            sources_per_line : int or list
                Number of sources per line \
                If int: same number for all source lines \
                Default is 1
            number_of_receiver_lines : int
                Number of receiver lines \
                Default is 1
            receivers_per_line : int or list
                Number of sources per line \
                If int: same number for all receiver lines \
                Default is 1
        """
        if number_of_source_lines == 1:
            start_last_source_line = start_first_source_line
            end_last_source_line = end_first_source_line

        if number_of_receiver_lines == 1:
            start_last_receivers_line = start_first_receivers_line
            end_last_receivers_line = end_first_receivers_line

        # Set the start and end positions of all sources lines
        start_source_position = self.__generate_list_of_equi_positions(start_first_source_line, start_last_source_line, number_of_source_lines)
        end_source_position = self.__generate_list_of_equi_positions(end_first_source_line, end_last_source_line, number_of_source_lines)

        # Set the start and end positions of all receivers lines
        start_receivers_position = self.__generate_list_of_equi_positions(start_first_receivers_line, start_last_receivers_line, number_of_receiver_lines)
        end_receivers_position = self.__generate_list_of_equi_positions(end_first_receivers_line, end_last_receivers_line, number_of_receiver_lines)

        # Set the receiver set
        receiver_set = ReceiverSet2D()
        for n in range(number_of_receiver_lines):
            if isinstance(receivers_per_line, int):
                number_of_receivers = receivers_per_line
            elif isinstance(receivers_per_line, list):
                assert len(number_of_receivers) == number_of_receiver_lines
                number_of_receivers = receivers_per_line[n]
            else:
                raise TypeError("The parameter `number_of_receivers` can only be an integer or a list of integer numbers")

            xr, yr = self.__generate_equi_positions_within_line(start_receivers_position[n], end_receivers_position[n], number_of_receivers)

            receiver_set_temp = ReceiverSet2D([Receiver2D(x, y) for x, y in list(zip(xr, yr))])
            receiver_set.append_set(deepcopy(receiver_set_temp))

        # Define all sources positions
        xs = []
        ys = []
        for n in range(number_of_source_lines):
            if isinstance(sources_per_line, int):
                number_of_sources = sources_per_line
            else:
                number_of_sources = sources_per_line[n]

            xst, yst = self.__generate_equi_positions_within_line(start_source_position[n], end_source_position[n], number_of_sources)

            for i in range(len(xst)):
                xs.append(xst[i])
                ys.append(yst[i])

        # Define all shots configuration
        # 1 source = 1 shot
        shots = []
        for i in range(len(xs)):
            source_set = SourceSet2D()

            shot_id = f"{i+1:05d}"
            srcpos = [xs[i], ys[i]]
            source_set.append(Source2D(*srcpos))
            shot = Shot2D(source_set, receiver_set, shot_id)

            shots.append(deepcopy(shot))

        self.shots = shots

    
    def __generate_list_of_equi_positions(self, first_line_position, last_line_position, number_of_lines):
        """
        Generate a list of equispaced lines start or end positions

        Parameters
        -----------
            first_line_position : float
                Coordinates of the first line point
            last_line_position : float
                Coordinates of the last line point
            number_of_lines : int
                Number of equispaced lines

        Returns
        --------
            positions : list of list of float
                Equispaced coordinates as required
        """
        assert len(first_line_position) == len(last_line_position)

        positions = [[x, y] for x, y in zip(
            np.linspace(first_line_position[0], last_line_position[0], number_of_lines),
            np.linspace(first_line_position[1], last_line_position[1], number_of_lines),
            )]
        
        return positions    
    

    def __generate_equi_positions_within_line(self, start_position, end_position, number_of_positions):
        """
        Generate the x, y equispaced coordinates within a line

        Parameters
        -----------
            start_position : float
                Coordinates of the start position
            last_line_position : float
                Coordinates of the end position
            number_of_positions : int
                Number of equispaced points on the line

        Returns
        --------
            x : list
                List of x coordinates
            y : list
                List of y coordinates
        """
        if start_position == end_position:
            number_of_positions = 1

        x = np.linspace(start_position[0], end_position[0], number_of_positions).tolist()
        y = np.linspace(start_position[1], end_position[1], number_of_positions).tolist()
        
        return x, y
